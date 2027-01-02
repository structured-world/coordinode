//! `ALTER NODE TYPE ... SET IMPLIES (...)` end to end: the new implication is
//! proved over the stored carriers of the type before it is put in force,
//! refused with the node that breaks it, and checked as a declaration is.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// `Thing` and `Task`, both STRICT with a title; `Activity` auxiliary.
fn things() -> Database {
    with_things(Database::open_in_memory().expect("open"))
}

/// Have each step of the fold of `db` drop one part, for a test that stops it
/// between two of them: `entries` is how many the part to drop first holds.
fn fold_a_part_at_a_time(db: &Database, entries: usize) {
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        // The entries and the part itself leave no place for the next one.
        fold_page: entries + 1,
        ..db.index_build_config()
    });
}

/// [`things`] in `db`.
fn with_things(mut db: Database) -> Database {
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING, due: TIMESTAMP)",
        "CREATE LABEL Activity AUXILIARY",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    db
}

pub(super) fn count(db: &mut Database, query: &str) -> usize {
    db.execute_cypher(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .len()
}

pub(super) fn refused(db: &mut Database, query: &str) -> String {
    match db.execute_cypher(query) {
        Ok(rows) => panic!("{query} was accepted: {rows:?}"),
        Err(e) => e.to_string(),
    }
}

/// The implication as the statement's `implies` column reports it.
fn implies_of(column: Option<&Value>) -> Vec<String> {
    match column {
        Some(Value::Array(labels)) => labels
            .iter()
            .map(|l| match l {
                Value::String(s) => s.clone(),
                other => panic!("label {other:?}"),
            })
            .collect(),
        other => panic!("implies {other:?}"),
    }
}

/// A type without stored nodes comes to imply a label at once, and its nodes
/// written afterwards are found under it.
#[test]
fn a_type_without_nodes_comes_to_imply_a_label() {
    let mut db = things();
    let rows = db
        .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("alter");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(implies_of(rows[0].get("implies")), ["Thing"]);
    assert_eq!(rows[0].get("changed"), Some(&Value::Bool(true)));
    db.execute_cypher("CREATE (:Task {title: 't'})")
        .expect("node");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 1);
}

/// A scan of a label a type comes to imply finds the type's stored nodes,
/// beside the label's own and those carrying it explicitly, each once; and
/// stops finding them when the implication is dropped, while the others
/// stay. Counted and paged the same way.
#[test]
fn a_label_scan_follows_the_implication_both_ways() {
    let mut db = things();
    db.execute_cypher(
        "CREATE (:Task {title: 'a'}), (:Task:Activity {title: 'b'}), (:Thing {title: 'c'})",
    )
    .expect("nodes");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("gain");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 3);
    assert_eq!(
        count(
            &mut db,
            "MATCH (n:Thing) RETURN n.title AS t ORDER BY t LIMIT 2"
        ),
        2
    );
    let rows = db
        .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
        .expect("count");
    assert_eq!(rows[0].get("c"), Some(&Value::Int(3)));
    db.execute_cypher("CREATE (:Task {title: 'd'})")
        .expect("a task written after the change");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 4);

    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("loss");
    assert_eq!(
        count(&mut db, "MATCH (n:Thing) RETURN n"),
        1,
        "the thing alone"
    );
    assert_eq!(
        count(&mut db, "MATCH (n:Task) RETURN n"),
        3,
        "tasks stay tasks"
    );
    assert_eq!(
        count(&mut db, "MATCH (n:Activity) RETURN n"),
        1,
        "an explicit label stays"
    );
    let rows = db
        .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
        .expect("count");
    assert_eq!(rows[0].get("c"), Some(&Value::Int(1)));
}

/// The stored nodes of a type are found under a label it comes to imply,
/// by a scan of the label and through an index on it, once the change
/// answers; and leave it when the implication is dropped.
#[test]
fn stored_carriers_follow_the_implication() {
    let mut db = things();
    db.execute_cypher("CREATE INDEX thing_title ON :Thing(title)")
        .expect("index");
    db.execute_cypher("CREATE (:Task {title: 'x'}), (:Task {title: 'y'}), (:Thing {title: 'x'})")
        .expect("nodes");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("alter over stored tasks");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 3, "scanned");
    assert_eq!(
        count(&mut db, "MATCH (n:Thing {title: 'x'}) RETURN n"),
        2,
        "through the index"
    );
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("implication dropped");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 1, "scanned");
    assert_eq!(
        count(&mut db, "MATCH (n:Thing {title: 'x'}) RETURN n"),
        1,
        "through the index"
    );
}

/// A uniqueness on a label a type comes to imply spans the type's stored
/// nodes: one holding a value a carrier of the label holds refuses the
/// change, which leaves the implication, the label's members and the
/// uniqueness as they were; once the value is free the change goes through
/// and the uniqueness binds the type's nodes.
#[test]
fn a_gained_uniqueness_over_a_held_value_refuses_the_change() {
    let mut db = things();
    db.execute_cypher("CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS UNIQUE")
        .expect("constraint");
    db.execute_cypher("CREATE (:Thing {title: 'x'}), (:Task {title: 'x'}), (:Task {title: 'y'})")
        .expect("nodes");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    assert!(err.contains('x') || err.contains("unique"), "{err}");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 1, "unchanged");
    db.execute_cypher("CREATE (:Thing {title: 'y'})")
        .expect("the old guarantee covers things alone");
    db.execute_cypher("MATCH (n:Task {title: 'x'}) SET n.title = 'z'")
        .expect("free x");
    db.execute_cypher("MATCH (n:Thing {title: 'y'}) DELETE n")
        .expect("free y");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("no value held twice now");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 3);
    let err = refused(&mut db, "CREATE (:Task {title: 'x'})");
    assert!(err.contains('x') || err.contains("unique"), "{err}");
    let err = refused(&mut db, "CREATE (:Thing {title: 'z'})");
    assert!(err.contains('z') || err.contains("unique"), "{err}");
}

/// The indexes that still keep parts apart, each with its selection: empty
/// once every concluded change is folded into the indexes' own entries.
fn unfolded(db: &Database) -> Vec<String> {
    use coordinode_modality::IndexStore as _;
    coordinode_modality::LocalIndexStore::new(db.engine())
        .list_definitions()
        .expect("definitions")
        .iter()
        .filter(|def| !def.selection.is_empty())
        .map(|def| format!("{:?}: {:?}", def.name, def.selection))
        .collect()
}

fn folded(db: &Database) -> bool {
    unfolded(db).is_empty()
}

/// Wait up to thirty seconds for the parts of the changes made to be folded:
/// a fold is background work, which a slow shared CI host runs late. The
/// failure names the change waited for and what is left, read in the same
/// look that found it unfolded.
pub(super) fn await_folded_after(db: &Database, change: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let left = unfolded(db);
        if left.is_empty() {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "parts left unfolded after {change}: {left:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn await_folded(db: &Database) {
    await_folded_after(db, "the changes made");
}

/// Once a change is put in force, what it kept apart is folded back into
/// the lookup's and the index's own entries: each scope is one again, the
/// label's counter answers the count and agrees with a scan, and an index
/// lookup finds the same nodes; both ways.
#[test]
fn a_concluded_change_is_folded_into_one_scope() {
    let mut db = things();
    db.execute_cypher("CREATE INDEX thing_title ON :Thing(title)")
        .expect("index");
    db.execute_cypher("CREATE (:Task {title: 'x'}), (:Task {title: 'y'}), (:Thing {title: 'x'})")
        .expect("nodes");
    let counted = |db: &mut Database| {
        let rows = db
            .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
            .expect("count");
        rows[0].get("c").cloned()
    };
    for (alter, members, through_index) in [
        ("ALTER NODE TYPE Task SET IMPLIES (Thing)", 3, 2),
        ("ALTER NODE TYPE Task SET IMPLIES ()", 1, 1),
    ] {
        db.execute_cypher(alter).expect(alter);
        await_folded(&db);
        assert_eq!(
            counted(&mut db),
            Some(Value::Int(members)),
            "{alter}: counter"
        );
        assert_eq!(
            count(&mut db, "MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n"),
            members as usize,
            "{alter}: scan"
        );
        assert_eq!(
            count(&mut db, "MATCH (n:Thing {title: 'x'}) RETURN n"),
            through_index,
            "{alter}: index"
        );
    }
}

/// A change put in force while a commit in flight holds back the fold of its
/// parts answers as in force, and once that commit has ended the parts are
/// folded with nothing else asked: the next change of the same label goes
/// through at its first run, the database never opened again.
/// Bug prevented: the parts were left for some other change to fold, and a
/// change of this label was refused before it could.
#[test]
fn a_change_follows_one_whose_fold_was_held_back() {
    use std::sync::mpsc::channel;

    let mut db = things();
    db.execute_cypher("CREATE (:Task {title: 'x'}), (:Thing {title: 'y'})")
        .expect("nodes");
    // The commit is admitted before the change concludes, so below the write
    // that puts its parts in force.
    let engine = db.engine_shared();
    let (admitted, admission) = channel();
    let (end, ended) = channel::<()>();
    let (concluded, conclusion) = channel();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        let holder = std::thread::spawn(move || {
            let oracle = engine.oracle().expect("oracle");
            let (_, held) = engine
                .pending_commits()
                .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                .expect("hold a commit in flight");
            admitted.send(()).expect("the test waits for it");
            // A test that failed ends it too.
            ended.recv().unwrap_or_default();
            drop(held);
        });
        admission.recv().expect("the commit is admitted");
        concluded.send(holder).expect("the test takes the holder");
    }));

    let rows = run_at_once(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)").expect("alter");
    assert_eq!(
        rows[0].get("operation"),
        Some(&Value::Null),
        "in force, not still being proved: {rows:?}"
    );
    let holder = conclusion.recv().expect("the holder");
    assert!(!folded(&db), "the commit in flight holds the fold back");
    end.send(()).expect("the holder waits");
    holder.join().expect("the commit ends");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 2, "in force");

    await_folded(&db);
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("the next change of the label");
    await_folded(&db);
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 1);
}

/// A commit in flight, admitted between the proof of the next change and the
/// write that puts it in force: it holds the fold of that change back.
pub(super) struct Held {
    end: std::sync::mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl Held {
    /// Run `change` with the commit admitted under its conclusion.
    pub(super) fn under(db: &Database, change: &str) -> Self {
        use std::sync::mpsc::channel;

        let engine = db.engine_shared();
        let (hold, held) = channel();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            let (admitted, admission) = channel();
            let (end, ended) = channel::<()>();
            let thread = std::thread::spawn(move || {
                let oracle = engine.oracle().expect("oracle");
                let (_, held) = engine
                    .pending_commits()
                    .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                    .expect("hold a commit in flight");
                admitted.send(()).expect("the test waits for it");
                // A test that failed ends it too.
                ended.recv().unwrap_or_default();
                drop(held);
            });
            admission.recv().expect("the commit is admitted");
            hold.send(Self { end, thread }).expect("the test takes it");
        }));
        let rows = run_at_once(db, change).expect(change);
        assert_eq!(rows[0].get("operation"), Some(&Value::Null), "{rows:?}");
        let held = held.recv().expect("the commit in flight");
        assert!(!folded(db), "the commit in flight holds the fold back");
        held
    }

    pub(super) fn end(self) {
        self.end.send(()).expect("the holder waits");
        self.thread.join().expect("the commit ends");
    }
}

/// [`while_the_fold_lands_then`], answering what `query` returned.
fn while_the_fold_lands(
    steps: usize,
    query: &str,
    pause: impl FnOnce(Box<dyn FnOnce() + Send>),
) -> Vec<coordinode_query::executor::row::Row> {
    while_the_fold_lands_then(steps, query, pause, |_| ()).0
}

/// Run `query` while a commit of the fold lands in the middle of it, the one
/// after `steps` others: it has its timestamp and waits for the journal when
/// the query starts, and is applied whole at the step `pause` installs a hook
/// in. The database holds two tasks and a thing. `then` looks at it once the
/// query has ended.
fn while_the_fold_lands_then<T>(
    steps: usize,
    query: &str,
    pause: impl FnOnce(Box<dyn FnOnce() + Send>),
    then: impl FnOnce(&Database) -> T,
) -> (Vec<coordinode_query::executor::row::Row>, T) {
    use std::sync::mpsc::channel;

    // On disk: a database in memory keeps no journal to hold a commit at.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = with_things(Database::open(dir.path()).expect("open"));
    db.execute_cypher("CREATE (:Task {title: 'x'}), (:Task {title: 'y'}), (:Thing {title: 'z'})")
        .expect("nodes");
    let db = &db;
    // The two tasks are what the change brings to `:Thing`.
    fold_a_part_at_a_time(db, 2);
    let held = Held::under(db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    let engine = db.engine_shared();
    // The fold stops for the journal to be taken once `steps` have committed.
    let (stepped, steps_done) = channel();
    let (go_on, goes_on) = channel::<()>();
    let mut left = steps;
    *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = Some(Box::new(move |_| {
        if left > 0 {
            left -= 1;
            if left == 0 {
                stepped.send(()).unwrap_or_default();
                goes_on.recv().unwrap_or_default();
            }
        }
        false
    }));
    let journal = if steps == 0 {
        let journal = engine.hold_journal();
        held.end();
        journal
    } else {
        held.end();
        steps_done.recv_timeout(PARKS_WITHIN).expect("the steps");
        let journal = engine.hold_journal();
        go_on.send(()).expect("the fold waits");
        journal
    }
    .expect("a journal");
    let pending = engine.pending_commits();
    let deadline = std::time::Instant::now() + PARKS_WITHIN;
    while pending.in_flight() == 0 {
        assert!(std::time::Instant::now() < deadline, "no fold commit");
        std::thread::yield_now();
    }

    let (reached, reaches) = channel();
    let (land, landed) = channel::<()>();
    pause(Box::new(move || {
        reached.send(()).unwrap_or_default();
        landed.recv().unwrap_or_default();
    }));
    let rows = std::thread::scope(|scope| {
        let reading = scope.spawn(|| run(db, query));
        let paused = reaches.recv_timeout(PARKS_WITHIN);
        let latest = engine.oracle().expect("oracle").current().as_raw();
        drop(journal);
        paused.unwrap_or_else(|e| panic!("{query} did not get to the pause: {e}"));
        pending
            .await_complete_at(latest, PARKS_WITHIN)
            .unwrap_or_else(|at| panic!("the commit at {at} did not land"));
        land.send(()).expect("the reader waits");
        reading.join().expect("the query ends").expect(query)
    });
    (rows, then(db))
}

/// A scan of the label finds each carrier once while the fold of the change
/// that gave it them moves their entries.
/// Bug prevented: the scan read the index's own entries before the fold's
/// commit and the part it moves them from after it, and answered without the
/// carriers moved.
#[test]
fn a_scan_the_fold_lands_in_finds_every_carrier() {
    let rows = while_the_fold_lands(0, "MATCH (n:Thing) RETURN n", |hook| {
        *coordinode_modality::index::BETWEEN_LABEL_SCOPES
            .lock()
            .expect("hook") = Some(hook);
    });
    assert_eq!(rows.len(), 3, "{rows:?}");
}

/// A write to every carrier of the label reaches each while the fold moves
/// their entries.
/// Bug prevented: the write chose its nodes as the scan did, and left the
/// carriers moved unwritten without a conflict.
#[test]
fn a_write_the_fold_lands_in_reaches_every_carrier() {
    let query = "MATCH (n:Thing) SET n.title = 'seen' RETURN n.title AS t";
    let titles = |rows: Vec<coordinode_query::executor::row::Row>| -> Vec<_> {
        rows.iter().map(|row| row.get("t").cloned()).collect()
    };
    let (rows, stored) = while_the_fold_lands_then(
        0,
        query,
        |hook| {
            *coordinode_modality::index::BETWEEN_LABEL_SCOPES
                .lock()
                .expect("hook") = Some(hook);
        },
        // Every node, not through the label the fold moves.
        |db| {
            await_folded(db);
            let stored = "MATCH (n) RETURN n.title AS t";
            titles(run(db, stored).expect(stored))
        },
    );
    let every = vec![Some(Value::String("seen".into())); 3];
    assert_eq!((titles(rows), stored), (every.clone(), every));
}

/// A count of the label counts each carrier once while the fold settles what
/// the change left pending for the counter.
/// Bug prevented: the count added the pending part as it stood before the
/// fold's commit to the counter as it stood after it.
#[test]
fn a_count_the_fold_lands_in_counts_every_carrier_once() {
    // The pending count is settled by the step dropping the label's second part.
    let rows = while_the_fold_lands(1, "MATCH (n:Thing) RETURN count(n) AS c", |hook| {
        *coordinode_query::index::lifecycle::AFTER_PENDING_COUNT.lock() = Some(hook);
    });
    assert_eq!(rows[0].get("c"), Some(&Value::Int(3)), "{rows:?}");
}

/// Told when the next change to wait for a fold has parked.
pub(super) fn next_fold_wait() -> std::sync::mpsc::Receiver<()> {
    let (parked, waits) = std::sync::mpsc::channel();
    *coordinode_query::index::lifecycle::ON_FOLD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    waits
}

/// How long a test waits for a change to park before it fails.
pub(super) const PARKS_WITHIN: std::time::Duration = std::time::Duration::from_secs(20);

/// Run `query` on a handle other statements use at the same time.
pub(super) fn run(
    db: &Database,
    query: &str,
) -> Result<Vec<coordinode_query::executor::row::Row>, coordinode_embed::DatabaseError> {
    db.execute_cypher_shared(query, None, None, None, None)
        .map(|answered| answered.rows)
}

/// [`run`], answered as soon as the change is published: the view its next
/// statement would read stays below a commit held in flight.
fn run_at_once(
    db: &Database,
    query: &str,
) -> Result<Vec<coordinode_query::executor::row::Row>, coordinode_embed::DatabaseError> {
    let options = coordinode_embed::db::StatementOptions {
        read_concern: Some(coordinode_core::txn::read_concern::ReadConcern {
            readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
            ..Default::default()
        }),
        ..Default::default()
    };
    db.execute_cypher_shared_with(query, None, None, &options)
        .map(|answered| answered.rows)
}

/// A change of the same label made while the fold of the one before is held
/// back waits for it and is made at its one run, by the same type or by
/// another; a change that shares nothing with it is made meanwhile.
/// Bug prevented: two changes in a row failed or not by whether a commit was
/// in flight between them, and the client had to repeat the second.
#[test]
fn a_change_waits_for_the_fold_it_overlaps() {
    for second in [
        "ALTER NODE TYPE Task SET IMPLIES ()",
        "ALTER NODE TYPE Chore SET IMPLIES (Thing)",
    ] {
        let mut db = things();
        for setup in [
            "CREATE NODE TYPE Chore WITH (title: STRING)",
            "CREATE (:Task {title: 'x'}), (:Thing {title: 'y'}), (:Chore {title: 'z'})",
        ] {
            db.execute_cypher(setup).expect(setup);
        }
        let held = Held::under(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
        let waits = next_fold_wait();

        let changed = std::thread::scope(|scope| {
            let waiting = scope.spawn(|| run(&db, second));
            if waits.recv_timeout(PARKS_WITHIN).is_err() {
                assert!(waiting.is_finished(), "{second}: neither waits nor ends");
                panic!("{second} did not wait: {:?}", waiting.join());
            }
            // The record as it stands: every view is below the commit held.
            let catalog = coordinode_modality::LocalSchemaStore::new(db.engine());
            let published = || catalog.label_changed_at("Unrelated").expect("the record");
            assert_eq!(published(), None, "not there yet");
            run_at_once(&db, "CREATE NODE TYPE Unrelated WITH (note: STRING)")
                .expect("a change that shares nothing");
            assert!(published().is_some(), "published beside the wait");
            assert!(!folded(&db), "the fold is still held back");
            assert!(!waiting.is_finished(), "{second} still waits for it");
            held.end();
            waiting.join().expect("the statement ends")
        });

        let rows = changed.unwrap_or_else(|e| panic!("{second}: {e}"));
        assert_eq!(rows[0].get("changed"), Some(&Value::Bool(true)), "{rows:?}");
        assert_eq!(rows[0].get("operation"), Some(&Value::Null), "{rows:?}");
        await_folded_after(&db, second);
        let schemas = db.label_schemas().expect("schemas");
        assert!(schemas.iter().any(|s| s.name == "Unrelated"), "{second}");
        let things = if second.contains("Chore") { 3 } else { 1 };
        assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), things);
    }
}

/// A change whose wait ends before the fold it overlaps answers the refusal,
/// with nothing of it in the catalog; the same statement is made once the
/// fold has gone through.
#[test]
fn a_change_outwaiting_the_fold_it_overlaps_is_refused() {
    let wait = std::time::Duration::from_millis(200);
    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Chore WITH (title: STRING)")
        .expect("type");
    let held = Held::under(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    let config = db.index_build_config();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        statement_wait: wait,
        ..config
    });

    // The record as it stands: every view is below the commit held.
    let changed_at = |db: &Database| {
        coordinode_modality::LocalSchemaStore::new(db.engine())
            .label_changed_at("Chore")
            .expect("the record")
            .expect("Chore")
    };
    let before = changed_at(&db);
    let begun = std::time::Instant::now();
    let why = refused(&mut db, "ALTER NODE TYPE Chore SET IMPLIES (Thing)");
    assert!(why.contains(":Thing is not folded yet"), "{why}");
    assert!(begun.elapsed() >= wait, "it did not wait");
    assert_eq!(changed_at(&db), before, "nothing of it is in the catalog");

    held.end();
    db.set_index_build_config(config);
    db.execute_cypher("ALTER NODE TYPE Chore SET IMPLIES (Thing)")
        .expect("made once the fold went through");
}

/// A change cancelled, or out of its own time, while it waits for a fold ends
/// there, the fold still held back, and is not made when the fold goes
/// through.
/// Bug prevented: the wait took only the configured one into account, and the
/// change was made for a caller that had given it up.
#[test]
fn a_change_given_up_while_it_waits_is_not_made() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_embed::DatabaseError;

    for ends in [BudgetStop::Cancelled, BudgetStop::Deadline] {
        let mut db = things();
        db.execute_cypher("CREATE NODE TYPE Chore WITH (title: STRING)")
            .expect("type");
        let held = Held::under(&db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
        let waits = next_fold_wait();
        let cancel = CancelFlag::new();
        let options = coordinode_embed::db::StatementOptions {
            cancel: Some(cancel.clone()),
            deadline: (ends == BudgetStop::Deadline)
                .then(|| std::time::Instant::now() + std::time::Duration::from_secs(1)),
            ..Default::default()
        };

        let answered = std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                db.execute_cypher_shared_with(
                    "ALTER NODE TYPE Chore SET IMPLIES (Thing)",
                    None,
                    None,
                    &options,
                )
            });
            waits.recv_timeout(PARKS_WITHIN).expect("it waits");
            if ends == BudgetStop::Cancelled {
                cancel.cancel();
            }
            waiting.join().expect("the statement ends")
        });
        assert!(
            matches!(&answered, Err(DatabaseError::Budget(stop)) if *stop == ends),
            "{ends:?}: {answered:?}"
        );
        assert!(!folded(&db), "{ends:?}: it ended before the fold");

        held.end();
        await_folded(&db);
        let schemas = db.label_schemas().expect("schemas");
        let chore = schemas.iter().find(|s| s.name == "Chore").expect("Chore");
        assert!(
            chore.implies().is_empty() && chore.candidate().is_none(),
            "{ends:?}: {chore:?}"
        );
    }
}

/// A change overlapping one that is still being proved is refused at once:
/// how long a proof takes is not bounded by the statement.
#[test]
fn a_change_overlapping_one_being_proved_is_refused_at_once() {
    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Chore WITH (title: STRING)")
        .expect("type");
    let config = db.index_build_config();
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        statement_wait: std::time::Duration::from_millis(50),
        ..config
    });
    let (proved, go_on) = std::sync::mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        go_on.recv().unwrap_or_default();
    }));
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("outwaited");
    db.set_index_build_config(config);

    let begun = std::time::Instant::now();
    refused(&mut db, "ALTER NODE TYPE Chore SET IMPLIES (Thing)");
    assert!(
        begun.elapsed() < config.statement_wait / 2,
        "waited for the proof: {:?}",
        begun.elapsed()
    );
    proved.send(()).expect("the proof stands");
}

/// A fold that ended without folding everything, with no later change or open
/// to ask for it, is taken up by the change it stands in the way of.
/// Bug prevented: the parts were left and every overlapping change refused.
#[test]
fn a_change_resumes_the_fold_it_overlaps() {
    let mut db = things();
    fold_a_part_at_a_time(&db, 0);
    db.execute_cypher("CREATE NODE TYPE Chore WITH (title: STRING)")
        .expect("type");
    let (stopped, at_stop) = std::sync::mpsc::channel();
    *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = Some(Box::new(move |_| {
        stopped.send(()).unwrap_or_default();
        true
    }));
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("alter");
    at_stop.recv().expect("the fold stopped");
    *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = None;
    assert!(!folded(&db), "a part is left");

    db.execute_cypher("ALTER NODE TYPE Chore SET IMPLIES (Thing)")
        .expect("the overlapping change");
    await_folded(&db);
}

/// The label counters answer every count exactly, as a scan of the label
/// does, at each transition a label's carriers go through: a type coming to
/// imply a label (checked while its parts are still kept apart, then after
/// they are folded on a reopen), a diamond of implications reaching a label
/// twice (counted once), an auxiliary label beside them, a node retyped,
/// one deleted, and an implication dropped; and again after a reopen.
#[test]
fn counts_agree_with_scans_across_every_transition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE NODE TYPE Sub IMPLIES (Task) WITH (title: STRING)",
        "CREATE LABEL Tag AUXILIARY",
        "CREATE (:Thing {title: 'a'}), (:Task {title: 'b'}), (:Task:Tag {title: 'c'}), \
         (:Sub {title: 'd'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let exact = |db: &mut Database, what: &str, [thing, task, sub, tag]: [i64; 4]| {
        for (label, want) in [("Thing", thing), ("Task", task), ("Sub", sub), ("Tag", tag)] {
            let counted = db
                .execute_cypher(&format!("MATCH (n:{label}) RETURN count(n) AS c"))
                .expect("count");
            assert_eq!(
                counted[0].get("c"),
                Some(&Value::Int(want)),
                "{what}: the counter of :{label}"
            );
            assert_eq!(
                count(db, &format!("MATCH (n:{label}) RETURN n")) as i64,
                want,
                "{what}: a scan of :{label}"
            );
        }
    };
    exact(&mut db, "declared", [1, 3, 1, 1]);

    // The fold stops after its first step: the change is in force with its
    // parts still kept apart.
    fold_a_part_at_a_time(&db, 3);
    *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = Some(Box::new(|_| true));
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("gain");
    assert!(!folded(&db), "the parts are still kept apart");
    exact(&mut db, "gained, unfolded", [4, 3, 1, 1]);
    *coordinode_query::index::lifecycle::AFTER_FOLD_STEP.lock() = None;
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    await_folded(&db);
    exact(&mut db, "gained, folded", [4, 3, 1, 1]);

    db.execute_cypher("ALTER NODE TYPE Sub SET IMPLIES (Task, Thing)")
        .expect("diamond");
    await_folded(&db);
    exact(&mut db, "a diamond", [4, 3, 1, 1]);

    db.execute_cypher("MATCH (n:Task {title: 'c'}) RETYPE NODE n TO Thing")
        .expect("retype");
    exact(&mut db, "retyped", [4, 2, 1, 1]);

    db.execute_cypher("MATCH (n:Task {title: 'b'}) DELETE n")
        .expect("delete");
    exact(&mut db, "deleted", [3, 1, 1, 1]);

    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("loss");
    await_folded(&db);
    exact(&mut db, "lost", [3, 1, 1, 1]);

    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    exact(&mut db, "reopened", [3, 1, 1, 1]);
}

/// Run `statement` in its own transaction and return its commit timestamp.
pub(super) fn commit(db: &mut Database, statement: &str) -> u64 {
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, statement, None)
        .unwrap_or_else(|e| panic!("{statement}: {e}"));
    db.commit_transaction(tx)
        .expect("commit")
        .commit_ts
        .as_raw()
}

/// Names and full-text scores of the things matching `words` through the
/// text index, by name; read at `as_of` when given.
fn text_hits(db: &mut Database, words: &str, as_of: Option<u64>) -> Vec<(String, f64)> {
    let as_of = as_of.map_or(String::new(), |ts| format!(" AS OF TIMESTAMP {ts}"));
    let query = format!(
        "MATCH (n:Thing) WHERE text_match(n.title, '{words}') \
         RETURN n.title AS name, text_score(n.title, '{words}') AS score \
         ORDER BY name{as_of}"
    );
    db.execute_cypher(&query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| match (row.get("name"), row.get("score")) {
            (Some(Value::String(name)), Some(Value::Float(score))) => (name.clone(), *score),
            other => panic!("row {other:?}"),
        })
        .collect()
}

/// A database of things only, the oracle a text read is compared with:
/// `titles` as the things a text index on `:Thing(title)` holds.
fn things_holding(dir: &std::path::Path, titles: &[&str]) -> Database {
    let mut db = Database::open(dir).expect("open");
    db.execute_cypher("CREATE NODE TYPE Thing WITH (title: STRING)")
        .expect("type");
    db.execute_cypher("CREATE TEXT INDEX thing_text ON :Thing(title)")
        .expect("text index");
    for title in titles {
        db.execute_cypher(&format!("CREATE (:Thing {{title: '{title}'}})"))
            .expect("thing");
    }
    db
}

fn assert_same_hits(read: &[(String, f64)], oracle: &[(String, f64)], what: &str) {
    assert_eq!(
        read.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        oracle.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        "{what}: {read:?} vs {oracle:?}"
    );
    for ((_, a), (_, b)) in read.iter().zip(oracle) {
        assert!((a - b).abs() < 1e-5, "{what}: {read:?} vs {oracle:?}");
    }
}

/// A text read keeps the interpretation of its view of the catalog. Once
/// the text index has brought a change of what a type implies back to one
/// interpretation, a read at a timestamp before the change still finds the
/// label's carriers then, and ranks them as an index holding only those
/// would; a read now finds the carriers the change put in force. Before the
/// index's own interpretation was compared with the reader's, an index that
/// had settled a later change answered the old view whole.
#[test]
fn a_text_read_keeps_its_views_interpretation_after_a_change() {
    text_reads_across_a_change(
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER NODE TYPE Task SET IMPLIES (Thing)",
        (&["rust graph"], &["rust graph", "rust rust tools"]),
    );
}

/// The other way round: a type stops implying the label. A read at a
/// timestamp before still finds the type's nodes, which its view of the
/// catalog holds as carriers although the type implies nothing now. Before
/// the carriers were judged by the view's own catalog, the type was passed
/// over for implying nothing in the latest one, and the old read lost them.
#[test]
fn a_text_read_before_a_lost_implication_keeps_its_carriers() {
    text_reads_across_a_change(
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (title: STRING)",
        "ALTER NODE TYPE Task SET IMPLIES ()",
        (&["rust graph", "rust rust tools"], &["rust graph"]),
    );
}

/// A thing and a task, a text index on `:Thing(title)`, the task's type
/// declared by `task` and changed by `alter`. Once the index settles the
/// change, a read at a timestamp before it ranks as an index of the
/// `then` titles, and a read now as one of the `now` titles.
fn text_reads_across_a_change(task: &str, alter: &str, (then, now): (&[&str], &[&str])) {
    let dirs = (
        tempfile::tempdir().expect("tempdir"),
        tempfile::tempdir().expect("tempdir"),
        tempfile::tempdir().expect("tempdir"),
    );
    let mut db = Database::open(dirs.0.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        task,
        "CREATE TEXT INDEX thing_text ON :Thing(title)",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    commit(&mut db, "CREATE (:Thing {title: 'rust graph'})");
    let before = commit(&mut db, "CREATE (:Task {title: 'rust rust tools'})");
    db.execute_cypher(alter).expect("alter");
    await_folded(&db);
    // The index itself comes to hold the facts now in force, so a read now
    // is answered from it rather than from the store.
    let in_force = coordinode_query::index::membership::label_carriers(db.engine(), "Thing")
        .expect("carriers");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while db.text_index_registry().held("Thing", "title")
        != Some(coordinode_query::index::selection::Held::built(
            in_force.clone(),
        ))
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the text index never settled the change: {:?}",
            db.text_index_registry().held("Thing", "title")
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let mut then = things_holding(dirs.1.path(), then);
    let mut now = things_holding(dirs.2.path(), now);
    for words in ["rust", "graph", "tools"] {
        assert_same_hits(
            &text_hits(&mut db, words, Some(before)),
            &text_hits(&mut then, words, None),
            &format!("{words} before the change"),
        );
        assert_same_hits(
            &text_hits(&mut db, words, None),
            &text_hits(&mut now, words, None),
            &format!("{words} now"),
        );
    }
}

/// A change of what a type implies is put in force only once the text index
/// on the label answers readers of the new carriers itself. With the index's
/// preparation held back, the ALTER does not complete; released, it does,
/// and a search right after it is the index's own answer, matching an index
/// that holds the new carriers alone. Before, the change went in force at
/// once and the index, holding only the old carriers, answered new readers
/// by reading every node of the store.
#[test]
fn a_change_waits_for_the_text_index_to_follow_it() {
    use std::sync::mpsc;
    use std::time::Duration;

    let dirs = (
        tempfile::tempdir().expect("tempdir"),
        tempfile::tempdir().expect("tempdir"),
    );
    let mut db = Database::open(dirs.0.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE TEXT INDEX thing_text ON :Thing(title)",
        "CREATE (:Thing {title: 'rust graph'}), (:Task {title: 'rust rust tools'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    #[derive(Debug, PartialEq)]
    enum Step {
        /// The worker began preparing the index and is held there.
        Preparing,
        /// The ALTER returned.
        Altered,
    }
    let (steps, step) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let preparing = steps.clone();
    *coordinode_embed::text_worker::WHILE_PREPARING.lock() = Some(Box::new(move || {
        let _ = preparing.send(Step::Preparing);
        let _ = released.recv();
    }));
    let alter = std::thread::spawn(move || {
        let altered = db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)");
        let _ = steps.send(Step::Altered);
        (db, altered)
    });
    // The ALTER returning first means the change went in force before the
    // index was even prepared for it.
    assert_eq!(
        step.recv_timeout(Duration::from_secs(30)),
        Ok(Step::Preparing),
        "the change was put in force before the text index followed it"
    );
    assert!(
        matches!(
            step.recv_timeout(Duration::from_millis(500)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "the change was put in force while the text index was being prepared"
    );
    release.send(()).expect("release the preparation");
    let (mut db, altered) = alter.join().expect("the ALTER thread");
    altered.expect("alter");

    let carriers = coordinode_query::index::membership::label_carriers(db.engine(), "Thing")
        .expect("carriers");
    let held = db
        .text_index_registry()
        .held("Thing", "title")
        .expect("the index");
    assert!(
        matches!(
            coordinode_query::index::selection::answer(carriers.as_ref(), &held),
            coordinode_query::index::selection::Answer::Whole
                | coordinode_query::index::selection::Answer::Without(_)
        ),
        "right after the change the index answers its readers itself: {held:?}"
    );
    let mut now = things_holding(dirs.1.path(), &["rust graph", "rust rust tools"]);
    for words in ["rust", "graph", "tools"] {
        assert_same_hits(
            &text_hits(&mut db, words, None),
            &text_hits(&mut now, words, None),
            &format!("{words} right after the change"),
        );
    }
}

/// The implication goes A→B→A: Task comes to imply Thing, stops, and comes
/// to imply it again, each change folded before the next. After each one
/// the label scan, its counter, a B-tree lookup and a full-text search all
/// answer the implication in force, and the text index ranks as one holding
/// exactly its carriers: nothing an earlier change kept apart leaks into a
/// later one.
#[test]
fn an_implication_changed_there_and_back_answers_each_state() {
    // What stops a fold the certification runs on its own threads is
    // logged there: printed into the test's output, a late fold shows why.
    // Process-wide, so the certification's threads log through it; a
    // subscriber already set by another test of this process serves as well.
    if let Err(already) = tracing_subscriber::fmt()
        .with_env_filter("coordinode_query::index::lifecycle::certify=warn")
        .with_test_writer()
        .try_init()
    {
        eprintln!("certification warnings go to the subscriber already set: {already}");
    }
    let dirs = (
        tempfile::tempdir().expect("tempdir"),
        tempfile::tempdir().expect("tempdir"),
        tempfile::tempdir().expect("tempdir"),
    );
    let mut db = Database::open(dirs.0.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE INDEX thing_title ON :Thing(title)",
        "CREATE TEXT INDEX thing_text ON :Thing(title)",
        "CREATE (:Thing {title: 'rust graph'}), (:Task {title: 'rust rust tools'})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let mut with_task = things_holding(dirs.1.path(), &["rust graph", "rust rust tools"]);
    let mut without = things_holding(dirs.2.path(), &["rust graph"]);
    for (step, (alter, carriers)) in [
        ("ALTER NODE TYPE Task SET IMPLIES (Thing)", 2),
        ("ALTER NODE TYPE Task SET IMPLIES ()", 1),
        ("ALTER NODE TYPE Task SET IMPLIES (Thing)", 2),
    ]
    .into_iter()
    .enumerate()
    {
        db.execute_cypher(alter).expect(alter);
        await_folded_after(&db, &format!("step {} ({alter})", step + 1));
        let in_force = coordinode_query::index::membership::label_carriers(db.engine(), "Thing")
            .expect("carriers");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while db.text_index_registry().held("Thing", "title")
            != Some(coordinode_query::index::selection::Held::built(
                in_force.clone(),
            ))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "{alter}: the text index never settled"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        assert_eq!(
            count(&mut db, "MATCH (n:Thing) WHERE n.title + '' <> '' RETURN n"),
            carriers,
            "{alter}: scan"
        );
        let rows = db
            .execute_cypher("MATCH (n:Thing) RETURN count(n) AS c")
            .expect("count");
        assert_eq!(
            rows[0].get("c"),
            Some(&Value::Int(carriers as i64)),
            "{alter}: counter"
        );
        assert_eq!(
            count(
                &mut db,
                "MATCH (n:Thing {title: 'rust rust tools'}) RETURN n"
            ),
            carriers - 1,
            "{alter}: B-tree lookup"
        );
        let oracle = if carriers == 2 {
            &mut with_task
        } else {
            &mut without
        };
        for words in ["rust", "graph", "tools"] {
            assert_same_hits(
                &text_hits(&mut db, words, None),
                &text_hits(oracle, words, None),
                &format!("{alter}: {words}"),
            );
        }
    }
}

/// Titles of the `k` things nearest `[1, 0]` through the vector index on
/// `:Thing(emb)`, nearest first; read at `as_of` when given.
fn nearest_things(db: &mut Database, k: usize, as_of: Option<u64>) -> Vec<String> {
    let as_of = as_of.map_or(String::new(), |ts| format!(" AS OF TIMESTAMP {ts}"));
    let query = format!(
        "MATCH (n:Thing) WITH n, vector_distance(n.emb, [1.0, 0.0]) AS d \
         ORDER BY d LIMIT {k} RETURN n.title AS title{as_of}"
    );
    let plan = db.explain_cypher(&query).expect("explain");
    assert!(plan.contains("HnswScan("), "not the index path:\n{plan}");
    db.execute_cypher(&query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| match row.get("title") {
            Some(Value::String(title)) => title.clone(),
            other => panic!("title {other:?}"),
        })
        .collect()
}

/// Wait until the vector index on `:Thing(emb)` holds the carriers of
/// `:Thing` now in force, and nothing of another interpretation.
fn await_vector_settled(db: &Database, what: &str) {
    let in_force = coordinode_query::index::membership::label_carriers(db.engine(), "Thing")
        .expect("carriers");
    let want = Some(coordinode_query::index::selection::Held::built(in_force));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while db.vector_index_registry().held("Thing", "emb") != want {
        assert!(
            std::time::Instant::now() < deadline,
            "{what}: the vector index never settled: {:?}",
            db.vector_index_registry().held("Thing", "emb")
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// A vector index on a label whose carriers a change of what a type implies
/// moves follows the change instead of refusing it. The nodes nearest the
/// query, the type's nodes far nearer than the label's own, are searched
/// through the index at each state: before the change and at a timestamp
/// before it, the label's own things alone; after it, the tasks too; and
/// after the implication is dropped again, the things alone. The index
/// itself comes to hold each interpretation in force, so the reads are its
/// own and not the store's.
#[test]
fn a_vector_index_follows_a_change_of_what_a_type_implies() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    // Tasks lie nearer the query than every thing, so a search that kept
    // them out by discarding a beam of nearest nodes would find nothing.
    for i in 0..40 {
        db.execute_cypher(&format!(
            "CREATE (:Task {{title: 'task{i:02}', emb: [1.0, {}]}})",
            f64::from(i) * 0.001
        ))
        .expect("task");
    }
    for i in 0..5 {
        db.execute_cypher(&format!(
            "CREATE (:Thing {{title: 'thing{i}', emb: [{}, 1.0]}})",
            -f64::from(i)
        ))
        .expect("thing");
    }
    let things: Vec<String> = (0..3).map(|i| format!("thing{i}")).collect();
    let tasks: Vec<String> = (0..3).map(|i| format!("task{i:02}")).collect();
    await_vector_settled(&db, "built");
    assert_eq!(nearest_things(&mut db, 3, None), things, "before");

    let before = commit(
        &mut db,
        "CREATE (:Thing {title: 'far', emb: [-100.0, 0.0]})",
    );
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("a vector index follows the change");
    await_folded(&db);
    await_vector_settled(&db, "gained");
    assert_eq!(nearest_things(&mut db, 3, None), tasks, "after");
    assert_eq!(
        nearest_things(&mut db, 3, Some(before)),
        things,
        "read at a timestamp before the change"
    );

    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("dropped");
    await_folded(&db);
    await_vector_settled(&db, "lost");
    assert_eq!(nearest_things(&mut db, 3, None), things, "dropped again");
}

/// Reads a worker is refused, for as long as [`Self::restore`] is not called.
struct RefusedReads {
    failing: std::sync::Arc<std::sync::atomic::AtomicBool>,
    refused: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl RefusedReads {
    /// Refuse the reads asked through `hook`.
    fn of(hook: &parking_lot::Mutex<Option<coordinode_embed::vector_worker::LookHook>>) -> Self {
        use std::sync::atomic::Ordering::SeqCst;
        let reads = Self {
            failing: std::sync::Arc::new(true.into()),
            refused: std::sync::Arc::new(0.into()),
        };
        let failing = std::sync::Arc::clone(&reads.failing);
        let refused = std::sync::Arc::clone(&reads.refused);
        *hook.lock() = Some(Box::new(move || {
            let fails = failing.load(SeqCst);
            refused.fetch_add(usize::from(fails), SeqCst);
            fails
        }));
        reads
    }

    fn count(&self) -> usize {
        self.refused.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Wait until `count` reads were refused in all.
    fn await_count(&self, count: usize, what: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while self.count() < count {
            assert!(
                std::time::Instant::now() < deadline,
                "never: {what}; {} of {count} reads refused",
                self.count()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn restore(&self) {
        self.failing
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A member puts a change of what a type implies in force before its index
/// follows it, and the nodes the index is to gain cannot be read. One
/// ordinary query, on an index whose readers wait for it, is already waiting
/// when the read it asked the worker for is refused as well. Once the nodes
/// read again that query answers, with its own bound, nothing written and
/// nothing else asked meanwhile. Before, a query asked once and then slept
/// until its bound refused it.
#[test]
fn a_waiting_query_outlives_a_second_unread_scan() {
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2", online_during_build: "block"}"#,
        "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})",
        "CREATE (:Task {title: 'task', emb: [1.0, 0.0]})",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    await_vector_settled(&db, "built");
    assert_eq!(nearest_things(&mut db, 1, None), ["thing"], "before");

    let scans = RefusedReads::of(&coordinode_embed::vector_worker::SCAN_FAILS);
    {
        let schemas = LocalSchemaStore::new(db.engine());
        let mut task = schemas.load_label("Task").expect("read").expect("declared");
        task.set_implies(vec!["Thing".into()]);
        task.schema_revision += 1;
        schemas.save_label(&task).expect("put in force");
    }
    // The write that has the worker look, before the query.
    db.execute_cypher("CREATE (:Thing {title: 'far', emb: [-9.0, 0.0]})")
        .expect("thing");
    scans.await_count(1, "the index begins to follow the change");
    let following = db.vector_index_registry().held("Thing", "emb");
    assert!(
        matches!(&following, Some(held) if matches!(held.candidate, Some((_, false)))),
        "the index prepares the change: {following:?}"
    );

    let before = scans.count();
    let query = std::thread::spawn(move || {
        let found = nearest_things(&mut db, 1, None);
        (db, found)
    });
    // Only the query asks for these, each once the one before was refused.
    scans.await_count(before + 3, "the waiting query asks again");
    assert!(!query.is_finished(), "the query waits for the index");
    scans.restore();

    let (db, found) = query.join().expect("the query");
    assert_eq!(found, ["task"], "the node the change gains is the nearest");
    await_vector_settled(&db, "followed");
}

/// A query waiting for a vector index to follow a change ends as soon as it
/// is cancelled, far before its bound, on both ways a query reads the index:
/// scanning it, and ranking the rows of a filter through it. The preparation
/// is held in the middle, so nothing it does wakes the query, and nothing is
/// written; it is not cancelled with the query, and once it goes on the index
/// answers. Before, a cancelled query slept until its bound.
#[test]
fn a_cancelled_query_stops_waiting_for_a_vector_index() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    use std::time::{Duration, Instant};

    // A query deaf to its cancellation ends with this bound, inside the time
    // a test may take.
    const BOUND: Duration = Duration::from_secs(20);
    const AT_ONCE: Duration = Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2", online_during_build: "block"}"#,
        // Enough rows that ranking them takes the index.
        "UNWIND range(1, 1000) AS i \
         CREATE (:Thing {title: 'thing', kind: 'k', emb: [-9.0, toFloat(i)]})",
        "CREATE (:Task {title: 'task', kind: 'k', emb: [1.0, 0.0]})",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    await_folded(&db);
    await_vector_settled(&db, "built");

    let (begun, begins) = std::sync::mpsc::channel();
    let (go, going) = std::sync::mpsc::channel::<()>();
    *coordinode_embed::vector_worker::SCAN_FAILS.lock() = Some(Box::new(move || {
        // Held once: both ends are gone after the test let it go on.
        if begun.send(()).is_ok() {
            let _released = going.recv().is_err();
        }
        false
    }));
    {
        let schemas = LocalSchemaStore::new(db.engine());
        let mut task = schemas.load_label("Task").expect("read").expect("declared");
        task.set_implies(vec!["Thing".into()]);
        task.schema_revision += 1;
        schemas.save_label(&task).expect("put in force");
    }
    db.execute_cypher("CREATE (:Thing {title: 'far', kind: 'k', emb: [-99.0, 0.0]})")
        .expect("thing");
    begins
        .recv_timeout(AT_ONCE)
        .expect("the index begins to follow the change");

    let ranked = "WITH n, vector_distance(n.emb, [1.0, 0.0]) AS d \
                  ORDER BY d LIMIT 1 RETURN n.title AS title";
    for (way, query) in [
        ("HnswScan(", format!("MATCH (n:Thing) {ranked}")),
        (
            "VectorTopK(",
            format!("MATCH (n:Thing) WHERE n.kind = 'k' {ranked}"),
        ),
    ] {
        let plan = db.explain_cypher(&query).expect("explain");
        assert!(plan.contains(way), "not by {way}:\n{plan}");
        let cancel = CancelFlag::new();
        let options = coordinode_embed::db::StatementOptions {
            cancel: Some(cancel.clone()),
            vector_build_wait: Some(BOUND),
            ..Default::default()
        };
        let (parked, waits) = std::sync::mpsc::channel();
        *coordinode_query::index::selection::ON_HELD_WAIT.lock() =
            Some(Box::new(move || parked.send(()).unwrap_or_default()));
        let (answered, took) = std::thread::scope(|scope| {
            let waiting =
                scope.spawn(|| db.execute_cypher_shared_with(&query, None, None, &options));
            waits.recv_timeout(AT_ONCE).expect("the query waits");
            let cancelled = Instant::now();
            cancel.cancel();
            (waiting.join().expect("it ends"), cancelled.elapsed())
        });
        assert!(
            matches!(
                &answered,
                Err(coordinode_embed::DatabaseError::Budget(
                    BudgetStop::Cancelled
                ))
            ),
            "{way}: {:?}",
            answered.map(|a| a.rows)
        );
        assert!(took < AT_ONCE, "{way}: deaf for {took:?}");
    }

    let held = db.vector_index_registry().held("Thing", "emb");
    assert!(
        matches!(&held, Some(held) if matches!(held.candidate, Some((_, false)))),
        "the index still prepares the change: {held:?}"
    );
    drop(begins);
    go.send(()).expect("the preparation is held");
    await_vector_settled(&db, "followed");
    assert_eq!(nearest_things(&mut db, 1, None), ["task"]);
}

/// Make Task imply Thing over the search index `ddl` creates while the looks
/// its worker takes at the catalog, asked through `looks`, fail, for more
/// looks than the change itself nudges the worker for. The catalog reads
/// again then, with nothing written: the waiting certification alone has the
/// worker look, and the change goes in force.
fn a_change_outlives_an_unread_catalog(
    ddl: &str,
    looks: &parking_lot::Mutex<Option<coordinode_embed::vector_worker::LookHook>>,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        statement_wait: std::time::Duration::from_secs(20),
        ..db.index_build_config()
    });
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        ddl,
        "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})",
        "CREATE (:Task {title: 'task', emb: [1.0, 0.0]})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let looks = RefusedReads::of(looks);

    let alter = std::thread::spawn(move || {
        let altered = db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)");
        (db, altered)
    });
    // A look reads the catalog twice before it fails, and the change nudges
    // the worker for a few looks at most: the waiting ALTER asks for the rest.
    looks.await_count(16, "the waiting change has the worker look again");
    assert!(
        !alter.is_finished(),
        "the change waits for the index to follow it"
    );
    looks.restore();

    let (db, altered) = alter.join().expect("the ALTER thread");
    altered.expect("alter");
    let carriers = coordinode_query::index::membership::label_carriers(db.engine(), "Thing")
        .expect("carriers")
        .expect("Thing has an identity");
    assert_eq!(carriers.implying.len(), 1, "the change never went in force");
}

/// A certification waiting for a vector index has its worker look at the
/// catalog again after a look that failed. Before, it waited for a write or
/// another change of the catalog, neither of which had to come.
#[test]
fn a_change_waiting_for_a_vector_index_outlives_an_unread_catalog() {
    a_change_outlives_an_unread_catalog(
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
        &coordinode_embed::vector_worker::LOOK_FAILS,
    );
}

/// The same for a certification waiting for a text index.
#[test]
fn a_change_waiting_for_a_text_index_outlives_an_unread_catalog() {
    a_change_outlives_an_unread_catalog(
        "CREATE TEXT INDEX thing_text ON :Thing(title)",
        &coordinode_embed::text_worker::LOOK_FAILS,
    );
}

/// A change stopped after its proof, before it places or concludes anything,
/// as a close there stops it, leaves the text and vector indexes answering
/// the implication in force until the close; the reopen takes the change
/// again and both indexes come to answer it: the tasks are found by their
/// words and are the nearest things.
#[test]
fn search_indexes_follow_a_change_concluded_after_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let things: Vec<String> = (0..3).map(|i| format!("thing{i}")).collect();
    let tasks: Vec<String> = (0..3).map(|i| format!("task{i:02}")).collect();
    let titled = |hits: Vec<(String, f64)>| hits.into_iter().map(|(t, _)| t).collect::<Vec<_>>();
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
            statement_wait: std::time::Duration::from_millis(200),
            ..db.index_build_config()
        });
        for ddl in [
            "CREATE NODE TYPE Thing WITH (title: STRING)",
            "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
            "CREATE NODE TYPE Task WITH (title: STRING)",
            "ALTER LABEL Task SET SCHEMA FLEXIBLE",
            "CREATE TEXT INDEX thing_text ON :Thing(title)",
            r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
        ] {
            db.execute_cypher(ddl)
                .unwrap_or_else(|e| panic!("{ddl}: {e}"));
        }
        for i in 0..20 {
            db.execute_cypher(&format!(
                "CREATE (:Task {{title: 'task{i:02}', emb: [1.0, {}]}})",
                f64::from(i) * 0.001
            ))
            .expect("task");
        }
        for i in 0..5 {
            db.execute_cypher(&format!(
                "CREATE (:Thing {{title: 'thing{i}', emb: [{}, 1.0]}})",
                -f64::from(i)
            ))
            .expect("thing");
        }
        await_vector_settled(&db, "built");
        // The statement returns once its wait runs out, which says nothing
        // of where the certification is: its proof is awaited on its own.
        // The proof is held until the statement returned, the order a slow
        // host gives it.
        let (returned, statement_returned) = std::sync::mpsc::channel::<()>();
        let (proved, proof) = std::sync::mpsc::channel();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            statement_returned.recv().expect("the statement returns");
            proved.send(()).expect("the test waits for the proof");
        }));
        coordinode_query::index::lifecycle::STOP_AFTER_PROOF
            .store(true, std::sync::atomic::Ordering::Release);
        let rows = db
            .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
            .expect("alter");
        assert!(
            matches!(rows[0].get("operation"), Some(Value::Int(_))),
            "an unfinished change names its operation: {rows:?}"
        );
        returned
            .send(())
            .expect("the proof waits for the statement");
        proof
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the certification reached its proof");
        // The stop is taken right after the proof's hook returns.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while coordinode_query::index::lifecycle::STOP_AFTER_PROOF
            .load(std::sync::atomic::Ordering::Acquire)
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the certification reached its proof and stopped there"
            );
            std::thread::yield_now();
        }
        assert_eq!(nearest_things(&mut db, 3, None), things, "before the close");
        assert!(
            titled(text_hits(&mut db, "task07", None)).is_empty(),
            "no task is a thing before the close"
        );
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !db
        .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .is_ok_and(|rows| rows[0].get("changed") == Some(&Value::Bool(false)))
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the reopen did not conclude the change"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    await_folded(&db);
    await_vector_settled(&db, "after the reopen");
    assert_eq!(nearest_things(&mut db, 3, None), tasks, "after the reopen");
    assert_eq!(
        titled(text_hits(&mut db, "task07", None)),
        ["task07"],
        "a task is found by its words after the reopen"
    );
}

/// A change refused by its proof leaves a vector index answering as before:
/// the members it kept for the withdrawn candidate leave the graph, and a
/// search through the index finds the label's own things alone.
#[test]
fn a_vector_index_drops_what_a_refused_change_kept() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
        "CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS UNIQUE",
        "CREATE (:Thing {title: 'same', emb: [0.0, 1.0]})",
        "CREATE (:Thing {title: 'thing', emb: [-1.0, 1.0]})",
        "CREATE (:Task {title: 'same', emb: [1.0, 0.0]})",
        "CREATE (:Task {title: 'task', emb: [1.0, 0.001]})",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    await_vector_settled(&db, "built");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    assert!(err.contains("same") || err.contains("unique"), "{err}");
    await_folded(&db);
    await_vector_settled(&db, "withdrawn");
    assert!(
        db.vector_index_registry().moved("Thing", "emb").is_empty(),
        "nothing kept apart"
    );
    assert_eq!(nearest_things(&mut db, 5, None), ["same", "thing"]);
}

/// The placement and folding of a change keep within the bytes a page may
/// hold. Long titles under a B-tree index, with pages far larger than the
/// bytes allow, are placed in halved pages and the change goes through,
/// every task found through the index. One task whose title alone does not
/// fit stops the work instead of growing past the bound: the change is
/// refused, and nothing it would have placed is left; with room for the
/// title, the same change goes through.
#[test]
fn an_implication_change_keeps_within_its_page_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let bytes = 64 * 1024;
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        reconcile_page: 512,
        fold_page: 512,
        maintenance_page_bytes: bytes,
        ..db.index_build_config()
    });
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "CREATE INDEX thing_title ON :Thing(title)",
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    let long = |n: usize| format!("{n:04}{}", "x".repeat(1000));
    for n in 0..60 {
        db.execute_cypher(&format!("CREATE (:Task {{title: '{}'}})", long(n)))
            .expect("task");
    }
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("placed in pages that fit");
    await_folded(&db);
    for n in [0, 31, 59] {
        assert_eq!(
            count(
                &mut db,
                &format!("MATCH (n:Thing {{title: '{}'}}) RETURN n", long(n))
            ),
            1,
            "task {n} through the index"
        );
    }
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("dropped again");
    await_folded(&db);

    // Within the length a key may take, past what one page may hold once
    // read, decoded and staged.
    let huge = "y".repeat(40_000);
    db.execute_cypher(&format!("CREATE (:Task {{title: '{huge}'}})"))
        .expect("a task whose title alone does not fit a page");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    assert!(err.contains("memory") || err.contains("page"), "{err}");
    await_folded(&db);
    assert_eq!(
        count(&mut db, "MATCH (n:Thing) RETURN n"),
        0,
        "nothing of the refused change is left"
    );

    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        maintenance_page_bytes: 64 * bytes,
        ..db.index_build_config()
    });
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("with room for the title, the same change goes through");
    await_folded(&db);
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 61);
}

/// What a placement learns of the catalog and the label lists it reuses
/// from node to node count against the same bytes as the rows it reads and
/// the postings it stages. A type implying three hundred labels with long
/// names: its one node, that node's postings and the label lists fit 128
/// KiB (they need under 96), but not with the names and closures both
/// interpretations learn (they need over 160). The change is refused,
/// leaving nothing, and goes through once the pages hold 4 MiB.
#[test]
fn an_implication_change_counts_its_catalog_in_the_page_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE NODE TYPE Task WITH (title: STRING)")
        .expect("task type");
    // Long names: the catalog the placement learns outweighs the postings
    // it stages for the same labels.
    let labels: Vec<String> = (0..300)
        .map(|n| format!("Wide{n:03}{}", "x".repeat(196)))
        .collect();
    for label in &labels {
        db.execute_cypher(&format!("CREATE NODE TYPE {label} WITH (title: STRING)"))
            .unwrap_or_else(|e| panic!("{label}: {e}"));
    }
    db.execute_cypher("CREATE (:Task {title: 't'})")
        .expect("task");
    let change = format!("ALTER NODE TYPE Task SET IMPLIES ({})", labels.join(", "));

    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        maintenance_page_bytes: 128 * 1024,
        ..db.index_build_config()
    });
    let err = refused(&mut db, &change);
    assert!(err.contains("memory") || err.contains("page"), "{err}");
    await_folded(&db);
    assert_eq!(
        count(&mut db, &format!("MATCH (n:{}) RETURN n", labels[0])),
        0
    );

    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        maintenance_page_bytes: 4 << 20,
        ..db.index_build_config()
    });
    db.execute_cypher(&change)
        .expect("with room for the catalog, the same change goes through");
    await_folded(&db);
    assert_eq!(
        count(&mut db, &format!("MATCH (n:{}) RETURN n", labels[299])),
        1
    );
}

/// One schema package moving a value's holder out of a label and another
/// into it: Chore stops implying Thing while Task starts, a Chore and a Task
/// holding the same title under a uniqueness on Thing. Each interpretation
/// holds the title once, so the change goes through although both holders
/// stand in the index while it is certified; then the uniqueness binds the
/// Task and no longer the Chore.
#[test]
fn a_coupled_change_moves_a_unique_value_between_holders() {
    use coordinode_embed::{Intent, LabelDeclaration, SchemaPackage};
    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Chore IMPLIES (Thing) WITH (title: STRING)")
        .expect("chore");
    db.execute_cypher("CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS UNIQUE")
        .expect("constraint");
    db.execute_cypher("CREATE (:Chore {title: 'v'}), (:Task {title: 'v'})")
        .expect("nodes");
    let declared = |name: &str, implies: &[&str]| {
        let current = db
            .label_schemas()
            .expect("schemas")
            .into_iter()
            .find(|s| s.name == name)
            .expect("declared");
        let revision = current.schema_revision;
        let mut schema = current;
        schema.set_implies(implies.iter().map(|l| (*l).to_string()).collect());
        LabelDeclaration {
            schema,
            intent: Intent::Change {
                expected_revision: revision,
            },
        }
    };
    let package = SchemaPackage {
        labels: vec![declared("Chore", &[]), declared("Task", &["Thing"])],
        constraints: Vec::new(),
        edge_types: Vec::new(),
    };
    let published = db.publish_schema(package).expect("publish");
    db.await_schema(&published, std::time::Duration::from_secs(30))
        .expect("await");
    let titles = |db: &mut Database, query: &str| {
        db.execute_cypher(query)
            .expect(query)
            .iter()
            .filter_map(|row| match row.get("l") {
                Some(Value::Array(labels)) => labels.first().cloned(),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        titles(
            &mut db,
            "MATCH (n:Thing {title: 'v'}) RETURN labels(n) AS l"
        ),
        [Value::String("Task".into())],
        "the Task holds the title under Thing now"
    );
    db.execute_cypher("CREATE (:Chore {title: 'v'})")
        .expect("a Chore is no Thing any more");
    let err = refused(&mut db, "CREATE (:Thing {title: 'v'})");
    assert!(err.contains('v') || err.contains("unique"), "{err}");
}

/// Setting the implication a type already has changes nothing, in whatever
/// order its labels are written and however often: no revision is published
/// and no proof begun.
/// Bug prevented: the labels as written were compared with the definition's
/// sorted ones, and the same set in another order was certified again.
#[test]
fn the_implication_in_force_is_unchanged() {
    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Item WITH (title: STRING)")
        .expect("another label to imply");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Item, Thing)")
        .expect("alter");
    let before = definition_of(&db, "Task");
    for again in ["Item, Thing", "Thing, Item", "Thing, Item, Thing"] {
        let rows = db
            .execute_cypher(&format!("ALTER NODE TYPE Task SET IMPLIES ({again})"))
            .expect(again);
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(implies_of(rows[0].get("implies")), ["Item", "Thing"]);
        assert_eq!(rows[0].get("changed"), Some(&Value::Bool(false)), "{again}");
        assert_eq!(rows[0].get("operation"), Some(&Value::Null), "{again}");
        assert_eq!(definition_of(&db, "Task"), before, "{again}");
    }
}

/// What the new implication may say is checked as a declaration is: the
/// implied label's properties must be declared by the type with their
/// types, nothing implies an auxiliary label or itself, the implication
/// forms no cycle, and only a declared type label is altered.
#[test]
fn the_new_implication_is_checked_as_a_declaration() {
    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Note WITH (body: STRING)")
        .expect("type without title");
    let err = refused(&mut db, "ALTER NODE TYPE Note SET IMPLIES (Thing)");
    assert!(err.contains("title"), "{err}");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Activity)");
    assert!(err.contains("auxiliary"), "{err}");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Task)");
    assert!(err.contains("itself"), "{err}");
    db.execute_cypher("CREATE NODE TYPE Twin WITH (title: STRING)")
        .expect("a type declaring what Thing does");
    db.execute_cypher("ALTER NODE TYPE Twin SET IMPLIES (Thing)")
        .expect("Twin implies Thing");
    let err = refused(&mut db, "ALTER NODE TYPE Thing SET IMPLIES (Twin)");
    assert!(err.contains("cycle") || err.contains("itself"), "{err}");
    let err = refused(&mut db, "ALTER NODE TYPE Activity SET IMPLIES (Thing)");
    assert!(err.contains("auxiliary"), "{err}");
    let err = refused(&mut db, "ALTER NODE TYPE Nowhere SET IMPLIES (Thing)");
    assert!(err.contains("not declared"), "{err}");
}

/// A stored carrier of the type that breaks an explicit constraint of a
/// label it would come to carry refuses the change: the node is named, the
/// implication in force stays, and the constraint keeps holding.
#[test]
fn a_carrier_breaking_a_gained_constraint_refuses_the_change() {
    let mut db = things();
    db.execute_cypher("CREATE CONSTRAINT thing_title FOR (n:Thing) REQUIRE n.title IS NOT NULL")
        .expect("constraint");
    db.execute_cypher("CREATE (:Task)")
        .expect("a task without a title");
    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    assert!(err.contains("Thing") && err.contains("title"), "{err}");
    assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 0);
    // The implication in force is still none, and the label stays free to
    // change once the carrier is fixed.
    db.execute_cypher("CREATE (:Task)")
        .expect("a task without a title is still a task");
    let rows = db
        .execute_cypher("ALTER NODE TYPE Task SET IMPLIES ()")
        .expect("nothing implied");
    assert_eq!(rows[0].get("changed"), Some(&Value::Bool(false)));
}

/// `Thing` with one node and a ready vector index of two dimensions, `Task`
/// free to hold a vector of any.
fn things_of_two_dimensions(dir: &std::path::Path) -> Database {
    let mut db = Database::open(dir).expect("open");
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        statement_wait: std::time::Duration::from_secs(10),
        ..db.index_build_config()
    });
    for statement in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2", dimensions: 2}"#,
        "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    await_vector_settled(&db, "built");
    db
}

/// How many members the graph of the vector index on `:Thing(emb)` holds.
fn indexed_things(db: &Database) -> usize {
    let graph = db
        .vector_index_registry()
        .get("Thing", "emb")
        .expect("the index");
    graph.read().expect("not poisoned").len()
}

/// Wait until the graph of the vector index on `:Thing(emb)` holds `members`.
fn await_indexed(db: &Database, members: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while indexed_things(db) != members {
        assert!(
            std::time::Instant::now() < deadline,
            "{} members, never {members}",
            indexed_things(db)
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// The vector index on `:Thing(emb)` is ready and its graph holds the nodes
/// titled `titles`, of all that have a vector, and nothing else; and a search
/// for as many is answered from that graph, nearest `[1, 0]` first as listed.
/// One for more than there are would be answered by a scan.
fn assert_served_by_the_graph(db: &mut Database, titles: &[&str]) {
    // The worker counts a commit as taken only after its vectors are in the
    // graph; a search between the two reads the commit's nodes from the store.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !super::vector_index_ddl::commits_taken(db) {
        assert!(
            std::time::Instant::now() < deadline,
            "the worker never took every commit"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let stored = db
        .execute_cypher("MATCH (n) WHERE n.emb IS NOT NULL RETURN n.title AS title, id(n) AS id")
        .expect("stored");
    let registry = db.vector_index_registry();
    let health = registry.health_snapshot("Thing", "emb").expect("health");
    assert!(health.is_ready(), "{health:?}");
    let mut held = Vec::new();
    for row in &stored {
        let (Some(Value::String(title)), Some(Value::Int(id))) = (row.get("title"), row.get("id"))
        else {
            panic!("title and id: {row:?}");
        };
        let id = coordinode_core::graph::node::NodeId::from_raw(*id as u64);
        if registry.holds("Thing", "emb", id) {
            held.push(title.as_str());
        }
    }
    held.sort_unstable();
    let mut want = titles.to_vec();
    want.sort_unstable();
    assert_eq!(held, want, "what the graph holds");
    assert_eq!(indexed_things(db), titles.len(), "and nothing deleted");
    assert_eq!(nearest_things(db, titles.len(), None), titles);
    let from_graph = coordinode_query::executor::runner::take_index_answer()
        .expect("the search is answered by the index");
    assert_eq!(from_graph.len(), titles.len(), "from the graph");
}

/// A stored carrier of the type whose vector an index of the label it would
/// come to carry cannot take refuses the change, as a constraint it breaks
/// does: the index and the node are named, and the label is served by the
/// same index as before. Once the vector is of the index's dimension the
/// same change goes in force and the node is found. Before, the change never
/// ended: the statement answered that it was still being proved.
#[test]
fn a_carrier_a_gained_vector_index_cannot_take_refuses_the_change() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    db.execute_cypher("CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})")
        .expect("no index of :Task says what it holds");

    let err = refused(&mut db, "ALTER NODE TYPE Task SET IMPLIES (Thing)");
    assert!(
        err.contains(":Thing(emb)") && err.contains("dimensions differ: 3 and 2"),
        "{err}"
    );
    await_folded(&db);
    await_vector_settled(&db, "withdrawn");
    assert_eq!(nearest_things(&mut db, 2, None), ["thing"], "every thing");
    assert_served_by_the_graph(&mut db, &["thing"]);

    db.execute_cypher("MATCH (t:Task) SET t.emb = [1.0, 0.0]")
        .expect("the vector is replaced");
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("nothing is left to refuse it");
    await_vector_settled(&db, "gained");
    assert_served_by_the_graph(&mut db, &["task", "thing"]);
}

/// While a change an index refused is still being certified, nothing written
/// meanwhile has the index read every node for it again: neither writes of
/// the label's own nodes nor another change of the catalog, which are not
/// held up either. Before, each of them did.
#[test]
fn a_refused_change_is_not_scanned_for_again() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    db.execute_cypher("CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})")
        .expect("task");
    await_folded(&db);

    let scans = std::sync::Arc::new(AtomicUsize::new(0));
    let (scanned, begins) = std::sync::mpsc::channel();
    let counted = std::sync::Arc::clone(&scans);
    *coordinode_embed::vector_worker::SCAN_FAILS.lock() = Some(Box::new(move || {
        counted.fetch_add(1, SeqCst);
        scanned.send(()).unwrap_or_default();
        false
    }));
    // The certification is held before it asks what the indexes made of it.
    let (go, going) = std::sync::mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        going.recv_timeout(SOON).unwrap_or_default();
    }));
    let options = coordinode_embed::db::StatementOptions::default();
    let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);

    let altered = std::thread::scope(|scope| {
        let altering = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
        begins
            .recv_timeout(SOON)
            .expect("the index reads the nodes");
        for (statement, members) in [
            ("CREATE (:Thing {title: 'second', emb: [0.0, 2.0]})", 2),
            ("CREATE NODE TYPE Unrelated WITH (title: STRING)", 2),
            ("CREATE (:Thing {title: 'third', emb: [0.0, 3.0]})", 3),
            ("CREATE (:Thing {title: 'fourth', emb: [0.0, 4.0]})", 4),
        ] {
            run(statement).unwrap_or_else(|e| panic!("{statement}: {e}"));
            await_indexed(&db, members);
        }
        assert_eq!(scans.load(SeqCst), 1, "the nodes were read again");
        go.send(()).expect("the certification is held");
        altering.join().expect("the ALTER thread")
    });
    let err = altered
        .expect_err("the index cannot take the task")
        .to_string();
    assert!(err.contains(":Thing(emb)"), "{err}");
}

/// The statement was refused for a vector the index on `:Thing(emb)` cannot
/// take, and not for anything else.
fn assert_vector_refused<T: std::fmt::Debug>(
    answered: Result<T, coordinode_embed::DatabaseError>,
    what: &str,
) {
    match answered {
        Err(coordinode_embed::DatabaseError::VectorRefused {
            label, property, ..
        }) => assert_eq!(
            (label.as_str(), property.as_str()),
            ("Thing", "emb"),
            "{what}"
        ),
        other => panic!("{what}: {other:?}"),
    }
}

/// Once a change is published, and until it is in force, a write of the type
/// is held to the vector indexes of the labels the type would come to imply:
/// one they cannot take is refused before it commits, whether it creates the
/// node or changes the vector of a stored one, and so is the commit of a
/// transaction that wrote it before the change was published. The change is
/// not refused for any of them: it goes in force with the nodes written
/// meanwhile that the index takes, served by the graph it was prepared in,
/// which is not built again. Before, such a write was committed and refused
/// the change.
#[test]
fn a_write_under_a_change_is_held_to_the_vector_indexes_it_brings() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    // Large enough for a change of its vector to be stored as a delta.
    db.execute_cypher(&format!(
        "CREATE (:Task {{title: 'task', emb: [1.0, 0.0], pad: '{}'}})",
        "x".repeat(8192)
    ))
    .expect("task");
    await_folded(&db);
    let earlier = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        earlier,
        "CREATE (:Task {title: 'earlier', emb: [1.0, 0.0, 0.0]})",
        None,
    )
    .expect("no index of :Task says what it holds");

    let (go, going) = std::sync::mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        going.recv_timeout(SOON).unwrap_or_default();
    }));
    let options = coordinode_embed::db::StatementOptions::default();
    let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);
    let registry = db.vector_index_registry();
    let rebuilt = std::sync::Arc::new(AtomicBool::new(false));
    let rebuilds = std::sync::Arc::clone(&rebuilt);

    let altered = std::thread::scope(|scope| {
        let altering = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
        let deadline = std::time::Instant::now() + SOON;
        while !matches!(
            registry.held("Thing", "emb"),
            Some(held) if matches!(held.candidate, Some((_, true)))
        ) {
            assert!(std::time::Instant::now() < deadline, "never prepared");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        *coordinode_query::index::vector_build::BEFORE_TAKE.lock() =
            Some(Box::new(move |_| rebuilds.store(true, SeqCst)));
        for write in [
            "CREATE (:Task {title: 'odd', emb: [1.0, 0.0, 0.0]})",
            "MATCH (t:Task {title: 'task'}) SET t.emb = [1.0, 0.0, 0.0]",
        ] {
            assert_vector_refused(run(write), write);
        }
        let committed = db.commit_transaction(earlier).map(|_| ());
        assert!(
            matches!(
                committed,
                Err(coordinode_embed::DatabaseError::InvariantRefused { .. }
                    | coordinode_embed::DatabaseError::TransactionConflict { .. })
            ),
            "written before the change was published: {committed:?}"
        );
        let second = run("CREATE (n:Task {title: 'second', emb: [1.0, 0.5]}) RETURN id(n) AS id")
            .expect("a task the index takes");
        let Some(Value::Int(second)) = second.rows[0].get("id") else {
            panic!("id: {:?}", second.rows);
        };
        let second = coordinode_core::graph::node::NodeId::from_raw(*second as u64);
        let deadline = std::time::Instant::now() + SOON;
        while !registry.holds("Thing", "emb", second) {
            assert!(std::time::Instant::now() < deadline, "never indexed");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        go.send(()).expect("the certification is held");
        altering.join().expect("the ALTER thread")
    });
    altered.expect("every stored task has a vector the index takes");
    await_folded(&db);
    await_vector_settled(&db, "gained");
    assert!(!rebuilt.load(SeqCst), "the index was built again");
    assert_eq!(count(&mut db, "MATCH (n:Task) RETURN n"), 2, "none refused");
    assert_served_by_the_graph(&mut db, &["task", "second", "thing"]);
}

/// A write that stores a node's vector as a change of its record is held to
/// the vector indexes of the labels its type implies, as one storing the
/// whole record is. Before, only those of the type itself were asked, and
/// the vector was committed for an index that could not take it.
#[test]
fn a_changed_vector_is_held_to_the_indexes_the_type_implies() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("a task is a thing");
    await_vector_settled(&db, "gained");
    // Large enough for a change of its vector to be stored as a delta.
    db.execute_cypher(&format!(
        "CREATE (:Task {{title: 'task', emb: [1.0, 0.0], pad: '{}'}})",
        "x".repeat(8192)
    ))
    .expect("task");
    await_indexed(&db, 2);

    let write = "MATCH (t:Task) SET t.emb = [1.0, 0.0, 0.0]";
    assert_vector_refused(db.execute_cypher(write), write);
    assert_served_by_the_graph(&mut db, &["task", "thing"]);
}

/// The statement was refused for vectors of two and of three dimensions meant
/// for the index on `:Thing(emb)`, whichever of them came first.
fn assert_two_and_three_differ<T: std::fmt::Debug>(
    answered: Result<T, coordinode_embed::DatabaseError>,
    what: &str,
) {
    use coordinode_vector::hnsw::VectorDomainError::DimensionMismatch;
    match answered {
        Err(coordinode_embed::DatabaseError::VectorRefused {
            label,
            property,
            error: DimensionMismatch { left, right },
            ..
        }) => assert_eq!(
            (
                label.as_str(),
                property.as_str(),
                left.min(right),
                left.max(right)
            ),
            ("Thing", "emb", 2, 3),
            "{what}"
        ),
        other => panic!("{what}: {other:?}"),
    }
}

/// The first vectors of an index that declares no dimension agree with one
/// another whichever way their nodes carry its label: tasks that would come
/// to carry it by a change being proved, and once that is in force, a task
/// beside a node of the label itself. A write of two dimensions is refused
/// before it commits and nothing of it lands; the change goes in force, and
/// the index then takes vectors of either one. Before, such a write was
/// committed: under the change it refused the change, and after it the index
/// went out of service.
#[test]
fn the_first_vectors_share_one_dimension_through_an_implication() {
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    await_vector_settled(&db, "built");

    let (go, going) = std::sync::mpsc::channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        going.recv_timeout(SOON).unwrap_or_default();
    }));
    let options = coordinode_embed::db::StatementOptions::default();
    let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);
    let registry = db.vector_index_registry();
    let two = "UNWIND [[1.0, 0.0], [1.0, 0.0, 0.0]] AS v CREATE (:Task {title: 'odd', emb: v})";
    let altered = std::thread::scope(|scope| {
        let altering = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
        let deadline = std::time::Instant::now() + SOON;
        while !matches!(
            registry.held("Thing", "emb"),
            Some(held) if matches!(held.candidate, Some((_, true)))
        ) {
            assert!(std::time::Instant::now() < deadline, "never prepared");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_two_and_three_differ(run(two), "under the change");
        go.send(()).expect("the certification is held");
        altering.join().expect("the ALTER thread")
    });
    altered.expect("no stored task has a vector the index cannot take");
    await_vector_settled(&db, "gained");

    let tx = db.begin_transaction().expect("begin");
    for statement in [
        "CREATE (:Task {title: 'odd', emb: [1.0, 0.0, 0.0]})",
        "CREATE (:Thing {title: 'odd', emb: [1.0, 0.0]})",
    ] {
        db.execute_in_transaction(tx, statement, None)
            .unwrap_or_else(|e| panic!("{statement}: the commit judges: {e}"));
    }
    assert_two_and_three_differ(db.commit_transaction(tx).map(|_| ()), "in force");
    assert_eq!(count(&mut db, "MATCH (n) RETURN n"), 0, "nothing landed");

    for statement in [
        "CREATE (:Task {title: 'task', emb: [1.0, 0.0]})",
        "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    await_indexed(&db, 2);
    assert_served_by_the_graph(&mut db, &["task", "thing"]);
}

/// `Thing` and `Task`, both FLEXIBLE, with a vector index on `:Thing(emb)`
/// that declares no dimension and has not taken one.
fn things_of_any_dimension(dir: &std::path::Path) -> Database {
    let mut db = Database::open(dir).expect("open");
    db.set_index_build_config(coordinode_query::index::IndexBuildConfig {
        statement_wait: std::time::Duration::from_secs(10),
        ..db.index_build_config()
    });
    for ddl in [
        "CREATE NODE TYPE Thing WITH (title: STRING)",
        "ALTER LABEL Thing SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE Task WITH (title: STRING)",
        "ALTER LABEL Task SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX thing_emb ON :Thing(emb) OPTIONS {metric: "l2"}"#,
    ] {
        db.execute_cypher(ddl)
            .unwrap_or_else(|e| panic!("{ddl}: {e}"));
    }
    await_vector_settled(&db, "built");
    db
}

/// The dimension the catalog says the vector index on `:Thing(emb)` took.
fn dimension_taken(db: &Database) -> Option<u32> {
    let def = super::helpers::index_named(db.engine(), "thing_emb").expect("the index");
    coordinode_modality::LocalIndexStore::new(db.engine())
        .bound_dimension(def.id)
        .expect("read the dimension")
}

/// The operation `created`, which created the vector index on `:Thing(emb)`,
/// is over as it ended, for inspection and for a cancellation, which changes
/// nothing of the index.
fn assert_creation_stands(
    db: &Database,
    created: coordinode_query::index::GenerationId,
    when: &str,
) {
    use coordinode_modality::{BuildState, IndexState};
    let state = || {
        let status = db
            .index_build(created, std::time::Duration::ZERO)
            .expect("inspect")
            .unwrap_or_else(|| panic!("{when}: the operation is unknown"));
        status.record.expect("recorded").state
    };
    assert_eq!(state(), BuildState::Published, "{when}");
    let cancelled = db.cancel_index_build(created).expect("cancel");
    assert!(!cancelled, "{when}: an operation that ended was cancelled");
    assert_eq!(state(), BuildState::Published, "{when}: after the cancel");
    let def = super::helpers::index_named(db.engine(), "thing_emb").expect("the index");
    assert_eq!(def.generation, created, "{when}: built again");
    assert!(
        !matches!(def.state, IndexState::Failed { .. }),
        "{when}: {:?}",
        def.state
    );
}

/// An index that took no dimension takes that of the nodes a change brings it
/// with the change, and the statement that created the index stays done: while
/// the index is prepared for the change, once it is in force, and after a
/// reopen, its operation reads as published and there is nothing of it to
/// cancel. The dimension is kept when every vector is gone.
/// Bug prevented: the change reopened the build of the CREATE, so its
/// operation read as running again and a cancellation of it failed an index
/// in service.
#[test]
fn a_change_gives_an_index_its_dimension_and_leaves_its_creation_done() {
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_any_dimension(dir.path());
    let created = super::helpers::index_named(db.engine(), "thing_emb")
        .expect("the index")
        .generation;
    db.execute_cypher("CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})")
        .expect("task");
    await_folded(&db);
    assert_creation_stands(&db, created, "before");
    assert_eq!(dimension_taken(&db), None, "no vector of its own yet");

    // Held as it begins to read the nodes the change brings.
    let (begun, begins) = std::sync::mpsc::channel();
    let (go, going) = std::sync::mpsc::channel::<()>();
    *coordinode_embed::vector_worker::SCAN_FAILS.lock() = Some(Box::new(move || {
        begun.send(()).unwrap_or_default();
        going.recv_timeout(SOON).unwrap_or_default();
        false
    }));
    let options = coordinode_embed::db::StatementOptions::default();
    let altered = std::thread::scope(|scope| {
        let altering = scope.spawn(|| {
            db.execute_cypher_shared_with(
                "ALTER NODE TYPE Task SET IMPLIES (Thing)",
                None,
                None,
                &options,
            )
        });
        begins
            .recv_timeout(SOON)
            .expect("the index reads the nodes");
        assert_creation_stands(&db, created, "while the change is prepared");
        assert_eq!(dimension_taken(&db), None, "the change is not in force");
        go.send(()).expect("the preparation is held");
        altering.join().expect("the ALTER thread")
    });
    altered.expect("the index takes the task");
    assert_eq!(dimension_taken(&db), Some(3), "with the change");
    assert_creation_stands(&db, created, "in force");

    let narrow = "CREATE (:Thing {title: 'narrow', emb: [1.0, 0.0]})";
    assert_vector_refused(db.execute_cypher(narrow), narrow);
    db.execute_cypher("CREATE (:Thing {title: 'thing', emb: [0.0, 1.0, 0.0]})")
        .expect("of the dimension taken");
    db.execute_cypher("MATCH (n) WHERE n.emb IS NOT NULL DELETE n")
        .expect("every vector goes");
    await_folded(&db);
    drop(db);

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_creation_stands(&db, created, "reopened");
    assert_vector_refused(db.execute_cypher(narrow), "reopened without a vector");
    assert_eq!(dimension_taken(&db), Some(3), "kept");
}

/// A node of the label itself fixes the dimension of an index after the index
/// was prepared for a change and before the change is decided. The write is
/// an ordinary one and lands; the change, which would bring the index a
/// vector stored before of another dimension, is refused naming the index,
/// whether or not the graph has learned of the write by then, and the index
/// goes on with the vector written. The nodes are read for the change once.
/// Bug prevented: once the index had a dimension, the change was judged by it
/// alone, so it came into force over a vector the index cannot hold.
#[test]
fn a_vector_written_after_the_preparation_refuses_a_change_of_another_dimension() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc::channel;
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    for graph_follows in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = things_of_any_dimension(dir.path());
        db.execute_cypher("CREATE (:Task {title: 'odd', emb: [1.0, 0.0, 0.0]})")
            .expect("task");
        await_folded(&db);

        let scans = std::sync::Arc::new(AtomicUsize::new(0));
        let counted = std::sync::Arc::clone(&scans);
        *coordinode_embed::vector_worker::SCAN_FAILS.lock() = Some(Box::new(move || {
            counted.fetch_add(1, SeqCst);
            false
        }));
        let (prepared, prepares) = channel();
        let (decide, deciding) = channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PREPARED.lock() = Some(Box::new(move || {
            prepared.send(()).unwrap_or_default();
            deciding.recv_timeout(SOON).unwrap_or_default();
        }));
        let (release, released) = channel::<()>();

        let options = coordinode_embed::db::StatementOptions::default();
        let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);
        let altered = std::thread::scope(|scope| {
            let altering = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
            prepares
                .recv_timeout(SOON)
                .expect("the index is prepared for the change");
            if !graph_follows {
                *coordinode_embed::vector_worker::BEFORE_FOLD.lock() = Some(Box::new(move || {
                    released.recv_timeout(SOON).unwrap_or_default();
                }));
            }
            run("CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})")
                .expect("the first vector of the label itself");
            assert_eq!(dimension_taken(&db), Some(2), "with the write");
            if graph_follows {
                let deadline = std::time::Instant::now() + SOON;
                while !matches!(
                    db.vector_index_registry().held("Thing", "emb"),
                    Some(held) if matches!(held.candidate, Some((_, false)))
                ) {
                    assert!(std::time::Instant::now() < deadline, "never refused");
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
            decide.send(()).expect("the change is held");
            altering.join().expect("the ALTER thread")
        });
        drop(release);
        let err = altered
            .expect_err("the index cannot hold the task")
            .to_string();
        assert!(
            err.contains(":Thing(emb)") && err.contains("dimensions differ: 3 and 2"),
            "graph follows {graph_follows}: {err}"
        );
        assert_eq!(scans.load(SeqCst), 1, "the nodes were read again");

        await_folded(&db);
        await_vector_settled(&db, "withdrawn");
        assert_eq!(count(&mut db, "MATCH (n:Thing) RETURN n"), 1);
        assert_served_by_the_graph(&mut db, &["thing"]);
        let odd = "CREATE (:Thing {title: 'odd', emb: [1.0, 0.0, 0.0]})";
        assert_vector_refused(db.execute_cypher(odd), odd);
        assert_eq!(dimension_taken(&db), Some(2));
    }
}

/// While a change is proved, the first task written settles the dimension the
/// change would give an index that has none, and no more than that: a second
/// task of another one is refused before it commits, and the index takes
/// nothing until the change is in force, when it takes the task's. A change
/// withdrawn gives it nothing, and it takes a vector of any dimension
/// afterwards.
#[test]
fn a_dimension_written_for_a_change_counts_only_with_the_change() {
    use std::sync::mpsc::channel;
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    for withdrawn in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = things_of_any_dimension(dir.path());
        let (proved, proves) = channel();
        let (go, going) = channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            proved.send(()).unwrap_or_default();
            going.recv_timeout(SOON).unwrap_or_default();
        }));
        let options = coordinode_embed::db::StatementOptions::default();
        let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);
        let altered = std::thread::scope(|scope| {
            let altering = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
            proves.recv_timeout(SOON).expect("the change is proved");
            run("CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})").expect("the first task");
            let other = "CREATE (:Task {title: 'other', emb: [1.0, 0.0]})";
            assert_two_and_three_differ(run(other), other);
            assert_eq!(dimension_taken(&db), None, "the change is not in force");
            if withdrawn {
                use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
                let task = LocalSchemaStore::new(db.engine())
                    .load_label("Task")
                    .expect("read")
                    .expect("declared");
                let certified = task.candidate().expect("published").operation;
                assert!(db.cancel_index_build(certified).expect("cancel"));
            }
            go.send(()).expect("the certification is held");
            altering.join().expect("the ALTER thread")
        });
        await_folded(&db);
        if withdrawn {
            altered.expect_err("the change was cancelled");
            await_vector_settled(&db, "withdrawn");
            assert_eq!(dimension_taken(&db), None, "nothing came of the change");
            db.execute_cypher("CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})")
                .expect("a vector of another dimension than the task's");
            assert_served_by_the_graph(&mut db, &["thing"]);
        } else {
            altered.expect("the index takes the task");
            await_vector_settled(&db, "gained");
            assert_eq!(dimension_taken(&db), Some(3));
            let narrow = "CREATE (:Thing {title: 'thing', emb: [0.0, 1.0]})";
            assert_two_and_three_differ(db.execute_cypher(narrow), narrow);
        }
    }
}

/// A vector index refusing a change ends it at once, while a text index of
/// the same label is still being prepared for it. Before, the change waited
/// for the text index first and heard of the refusal only after it.
#[test]
fn a_refused_change_does_not_wait_for_a_text_index() {
    use std::sync::mpsc::channel;
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    db.execute_cypher("CREATE TEXT INDEX thing_text ON :Thing(title)")
        .expect("text index");
    db.execute_cypher("CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})")
        .expect("task");
    await_folded(&db);

    // The text index is held at its preparation until the ALTER answered,
    // and the vector index meets the task once the change waits for one.
    let (release, released) = channel::<()>();
    *coordinode_embed::text_worker::WHILE_PREPARING.lock() = Some(Box::new(move || {
        released.recv().unwrap_or_default();
    }));
    let (parked, waits) = channel::<()>();
    *coordinode_query::index::selection::ON_HELD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    *coordinode_embed::vector_worker::SCAN_FAILS.lock() = Some(Box::new(move || {
        waits.recv_timeout(SOON).unwrap_or_default();
        false
    }));

    let answered = db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)");
    drop(release);
    let err = answered
        .expect_err("the index cannot take the task")
        .to_string();
    assert!(
        err.contains(":Thing(emb)") && err.contains("dimensions differ: 3 and 2"),
        "{err}"
    );
}

/// A change waits for the search indexes of the labels it moves alone: one
/// of another label is put in force while a change an index refused is still
/// being certified. Before, it waited for that index as well, until the
/// other change was withdrawn.
#[test]
fn a_change_does_not_wait_for_an_index_another_change_moves() {
    use std::sync::mpsc::channel;
    const SOON: std::time::Duration = std::time::Duration::from_secs(10);

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = things_of_two_dimensions(dir.path());
    for statement in [
        "CREATE NODE TYPE Place WITH (title: STRING)",
        "ALTER LABEL Place SET SCHEMA FLEXIBLE",
        "CREATE NODE TYPE City WITH (title: STRING)",
        "ALTER LABEL City SET SCHEMA FLEXIBLE",
        r#"CREATE VECTOR INDEX place_emb ON :Place(emb) OPTIONS {metric: "l2", dimensions: 3}"#,
        "CREATE (:City {title: 'city', emb: [1.0, 0.0, 0.0]})",
        "CREATE (:Task {title: 'task', emb: [1.0, 0.0, 0.0]})",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    await_folded(&db);

    let (proved, held) = channel::<()>();
    let (go, going) = channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        proved.send(()).unwrap_or_default();
        going.recv().unwrap_or_default();
    }));
    let options = coordinode_embed::db::StatementOptions::default();
    let run = |query: &str| db.execute_cypher_shared_with(query, None, None, &options);

    let (refused, changed) = std::thread::scope(|scope| {
        let refusing = scope.spawn(|| run("ALTER NODE TYPE Task SET IMPLIES (Thing)"));
        let proof = held.recv_timeout(SOON);
        let changed = run("ALTER NODE TYPE City SET IMPLIES (Place)").map(|_| ());
        drop(go);
        proof.expect("the first change is held");
        (refusing.join().expect("the ALTER thread"), changed)
    });
    changed.expect("it moves no index the other does");
    let err = refused
        .expect_err("the index cannot take the task")
        .to_string();
    assert!(err.contains(":Thing(emb)"), "{err}");
}

/// What publishing a change reads of the catalog and stages for it counts
/// against the statement's own memory: in a statement too small for it the
/// change is refused before anything of it is published, so the same change
/// in a statement with room succeeds afterwards, however many unrelated
/// indexes the catalog holds.
#[test]
fn an_implication_change_publishes_within_the_statement_memory() {
    let mut db = things();
    db.execute_cypher("CREATE INDEX thing_title ON :Thing(title)")
        .expect("index");
    db.execute_cypher("CREATE NODE TYPE Other WITH (title: STRING)")
        .expect("other");
    for n in 0..50 {
        db.execute_cypher(&format!(
            "CREATE INDEX other_title_{n}_{} ON :Other(title)",
            "x".repeat(60)
        ))
        .expect("unrelated index");
    }
    db.set_query_memory_limit(512).expect("limit");
    match db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)") {
        Err(coordinode_embed::DatabaseError::Budget(_)) => {}
        other => panic!("not refused by the statement's memory: {other:?}"),
    }
    db.set_query_memory_limit(256 * 1024).expect("limit");
    let rows = db
        .execute_cypher("ALTER NODE TYPE Task SET IMPLIES (Thing)")
        .expect("the change, nothing of the refused one published");
    assert_eq!(implies_of(rows[0].get("implies")), ["Thing"]);
}

/// The definition of `label` in the catalog.
fn definition_of(db: &Database, label: &str) -> coordinode_core::schema::definition::LabelSchema {
    use coordinode_modality::SchemaStore as _;
    coordinode_modality::LocalSchemaStore::new(db.engine())
        .load_label(label)
        .expect("read the catalog")
        .expect("declared")
}

/// A change that moves one label goes through all its type implies on either
/// side of it, and pays for that: over hundreds of ancestors, each reached in
/// many ways, a statement without room for them is refused before anything is
/// published, the definition standing as it was. With room for each ancestor
/// once the change is put in force, and moves the one label it is about.
/// Bug prevented: the names met were held outside the statement's memory,
/// each as many times as a way led to it.
#[test]
fn a_small_change_over_many_common_ancestors_is_paid_for() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::DatabaseError;
    use coordinode_embed::db::StatementOptions;
    use coordinode_modality::SchemaStore as _;

    // Two a layer: a definition of theirs is small against all the names.
    const LAYERS: usize = 128;
    const WIDE: usize = 2;
    const CHANGE: &str = "ALTER NODE TYPE Task SET IMPLIES (L00x00, Gained)";
    // Every ancestor's name is longer than a kilobyte.
    let long = "x".repeat(1 << 10);
    let name = |layer: usize, at: usize| match (layer, at) {
        (0, 0) => "L00x00".to_string(),
        _ => format!("L{layer:03}x{at:02}{long}"),
    };

    let mut db = things();
    db.execute_cypher("CREATE NODE TYPE Gained WITH (title: STRING)")
        .expect("the label to gain");
    let store = coordinode_modality::LocalSchemaStore::new(db.engine());
    for layer in (0..LAYERS).rev() {
        for at in 0..WIDE {
            let mut label =
                coordinode_core::schema::definition::LabelSchema::new_node_id(name(layer, at));
            if layer + 1 < LAYERS {
                label.set_implies((0..WIDE).map(|to| name(layer + 1, to)).collect());
            }
            store.save_label(&label).expect("an ancestor");
        }
    }
    db.execute_cypher("ALTER NODE TYPE Task SET IMPLIES (L00x00)")
        .expect("the common part");
    let before = definition_of(&db, "Task");

    let within = |limit: u64| {
        let options = StatementOptions {
            query_memory_limit: Some(limit),
            ..StatementOptions::default()
        };
        db.execute_cypher_shared_with(CHANGE, None, None, &options)
    };
    let names = (LAYERS * WIDE * long.len()) as u64;
    let refused = within(names).map(|changed| changed.rows);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { limit, .. })) if limit == names
        ),
        "{refused:?}"
    );
    assert_eq!(definition_of(&db, "Task"), before, "refused for memory");

    let changed = within(16 * names).expect("room for each ancestor once");
    assert_eq!(changed.rows[0].get("changed"), Some(&Value::Bool(true)));
    assert_eq!(definition_of(&db, "Task").implies(), ["Gained", "L00x00"]);
    db.execute_cypher("CREATE (:Task {title: 'late'})")
        .expect("a carrier");
    for label in ["Gained", "L00x00"] {
        let query = format!("MATCH (n:{label}) RETURN n");
        assert_eq!(count(&mut db, &query), 1, "{label}");
    }
}
