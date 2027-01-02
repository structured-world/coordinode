//! What a statement holds while its caller waits for it.

use std::sync::Arc;
use std::sync::mpsc::channel;

use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
use coordinode_core::graph::types::Value;
use coordinode_modality::{IndexStore as _, LocalIndexStore, LocalSchemaStore, SchemaStore as _};
use coordinode_query::executor::catalog_wait::CatalogWait;

use super::super::{StatementRest, StatementWait};
use super::*;

const NAME: usize = 8 << 10;

fn long(name: &str) -> String {
    format!("{name}{}", "x".repeat(NAME))
}

/// A statement changing the catalog of the type Task, and what it answers.
struct Change {
    what: &'static str,
    /// Run before it, after the type is declared.
    setup: Vec<String>,
    ddl: String,
    /// The name it gives or rebuilds; none for a change of what Task implies.
    name: Option<String>,
    /// What its answer says once it was carried out.
    answer: Vec<(&'static str, Value)>,
    /// The bytes of the names it waits with.
    names: u64,
}

fn changes() -> Vec<Change> {
    let text = |text: &str| Value::String(text.into());
    let [before, wanted] = ["Before", "Wanted"].map(long);
    let named = long("named");
    let held = named.len() as u64;
    let of_name = |what, setup: &[String], ddl: String, answer: &[(&'static str, Value)]| Change {
        what,
        setup: setup.to_vec(),
        ddl,
        name: Some(named.clone()),
        answer: answer.to_vec(),
        names: held,
    };
    let index = format!("CREATE INDEX {named} ON :Task(title)");
    let constraint =
        |rule: &str| format!("CREATE CONSTRAINT {named} FOR (t:Task) REQUIRE t.title {rule}");
    let ready = [("index", text(&named)), ("state", text("READY"))];
    let active = [("constraint", text(&named)), ("state", text("ACTIVE"))];
    vec![
        Change {
            what: "SET IMPLIES",
            setup: vec![
                format!("CREATE NODE TYPE {before} WITH (title: STRING)"),
                format!("CREATE NODE TYPE {wanted} WITH (title: STRING)"),
                format!("ALTER NODE TYPE Task SET IMPLIES ({before})"),
            ],
            ddl: format!("ALTER NODE TYPE Task SET IMPLIES ({wanted})"),
            name: None,
            names: (before.len() + wanted.len()) as u64,
            answer: vec![
                ("implies", Value::Array(vec![Value::String(wanted)])),
                ("operation", Value::Null),
            ],
        },
        of_name("CREATE INDEX", &[], index.clone(), &ready),
        of_name("REINDEX", &[index], format!("REINDEX {named}"), &ready),
        of_name(
            "CREATE UNIQUE INDEX",
            &[],
            format!("CREATE UNIQUE INDEX {named} ON :Task(title)"),
            &ready,
        ),
        of_name("a unique one", &[], constraint("IS UNIQUE"), &active),
        of_name("a present one", &[], constraint("IS NOT NULL"), &active),
    ]
}

/// A database with a node of Task, ready for `change`.
fn prepared(change: &Change) -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let first = [
        "CREATE NODE TYPE Task WITH (title: STRING)".to_string(),
        "CREATE (:Task {title: 'a'})".to_string(),
    ];
    for statement in first.iter().chain(&change.setup) {
        db.execute_cypher_shared(statement, None, None, None, None)
            .expect("the setup");
    }
    (db, dir)
}

/// What the catalog has of what a [`Change`] changes: what Task implies, how
/// many constraints it has, whether another definition of it is being
/// proved, and the generation of the index `name`.
fn catalog(db: &Database, name: Option<&str>) -> (Vec<String>, usize, bool, Option<u64>) {
    let task = LocalSchemaStore::new(db.engine())
        .load_label("Task")
        .expect("read the catalog")
        .expect("declared");
    let indexes = LocalIndexStore::new(db.engine());
    let index = name
        .and_then(|name| indexes.resolve_name(name).expect("read the name"))
        .and_then(|id| indexes.load_definition(id).expect("read the index"));
    (
        task.implies().to_vec(),
        task.constraints().len(),
        task.candidate().is_some(),
        index.map(|index| index.generation.as_raw()),
    )
}

/// A statement stopped before the wait for the operation of its change.
struct Stopped {
    wait: StatementWait,
    rest: StatementRest,
    budget: Arc<QueryBudget>,
}

/// Run `change` up to that wait, taking the ones before it.
fn stopped(
    db: &Database,
    change: &Change,
    options: &StatementOptions,
) -> Result<Stopped, DatabaseError> {
    let mut left = None;
    let hand_back = HandBack::Waits {
        ended: None,
        slot: &mut left,
    };
    db.shared_statement(&change.ddl, None, None, options, None, hand_back)?;
    loop {
        let ParkedStatement { wait, rest } = match left.take() {
            Some(HandedBack::Parked(parked)) => *parked,
            Some(_) => panic!("{}: handed back for another wait", change.what),
            None => panic!("{}: it waited for nothing", change.what),
        };
        let budget = Arc::clone(&rest.session.budget);
        if matches!(wait, StatementWait::Catalog(CatalogWait::Proof(_))) {
            return Ok(Stopped { wait, rest, budget });
        }
        // The fold of the setup's own change, still going on.
        let ended = wait.outwait(&budget)?;
        let hand_back = HandBack::Waits {
            ended: Some(ended),
            slot: &mut left,
        };
        db.go_on(rest, hand_back)?;
    }
}

/// Wait for the operation and go on to the answer.
fn answered(db: &Database, stopped: Stopped) -> Result<Vec<Row>, DatabaseError> {
    let Stopped { wait, rest, budget } = stopped;
    let ended = wait.outwait(&budget)?;
    let hand_back = HandBack::Waits {
        ended: Some(ended),
        slot: &mut None,
    };
    db.go_on(rest, hand_back).map(|(rows, ..)| rows)
}

#[track_caller]
fn assert_answers(change: &Change, rows: &[Row]) {
    assert_eq!(rows.len(), 1, "{}", change.what);
    for (column, value) in &change.answer {
        assert_eq!(rows[0].get(*column), Some(value), "{}", change.what);
    }
}

fn limited(limit: u64) -> StatementOptions {
    StatementOptions {
        query_memory_limit: Some(limit),
        ..Default::default()
    }
}

/// The names a change answers from stay paid for while it waits for its
/// operation with the database given back, and as it goes on, until it
/// answers. Its plan is the one kept for the statement, not a copy.
/// Bug prevented: the statement gave their bytes back as it stopped, the
/// names still held, and copied all of them, and its plan, to go on.
#[test]
fn a_change_waiting_at_its_caller_pays_for_its_names() {
    for change in changes() {
        let what = change.what;
        let (db, _dir) = prepared(&change);
        let Stopped { wait, rest, budget } =
            stopped(&db, &change, &StatementOptions::default()).expect("it stops");
        let waiting = budget.memory_used();
        assert!(waiting >= change.names, "{what}: {waiting}");
        assert!(rest.plan.own.is_none(), "{what}: it runs the plan kept");

        let ended = wait.outwait(&budget).expect("carried out");
        assert_eq!(budget.memory_used(), waiting, "{what}: held as before");
        let hand_back = HandBack::Waits {
            ended: Some(ended),
            slot: &mut None,
        };
        let (rows, ..) = db.go_on(rest, hand_back).expect("answered");
        assert_answers(&change, &rows);
        let left = budget.memory_used();
        assert!(
            left <= waiting - change.names,
            "{what}: {left} of {waiting}"
        );
        assert_eq!(Arc::strong_count(&budget), 1, "{what}: nothing holds on");
    }
}

/// A change without the room for what it is to wait with is refused before
/// anything of it is published; with the room a whole run took, it answers
/// the same.
#[test]
fn a_change_short_of_room_to_wait_is_refused_before_it_is_made() {
    for change in changes() {
        let what = change.what;
        let (db, _dir) = prepared(&change);
        let stop = stopped(&db, &change, &StatementOptions::default()).expect("it stops");
        let budget = Arc::clone(&stop.budget);
        let waiting = budget.memory_used();
        assert_answers(&change, &answered(&db, stop).expect("answered"));
        let whole = budget.memory_peak();

        let (db, _dir) = prepared(&change);
        let name = change.name.as_deref();
        let before = catalog(&db, name);
        let refused = stopped(&db, &change, &limited(waiting - 1)).map(|_| ());
        assert!(
            matches!(
                refused,
                Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
            ),
            "{what}: {refused:?}"
        );
        assert_eq!(catalog(&db, name), before, "{what}: nothing published");
        let stop = stopped(&db, &change, &limited(whole)).expect("it stops");
        assert_answers(&change, &answered(&db, stop).expect("answered"));
    }
}

/// One cancelled while it waits gives the names back with the wait, and all
/// else it holds as the rest of it goes; its change stands.
#[test]
fn a_change_cancelled_at_its_wait_gives_its_names_back() {
    for change in changes() {
        let what = change.what;
        let (db, _dir) = prepared(&change);
        let name = change.name.as_deref();
        let before = catalog(&db, name);
        // The operation does not end while the statement waits: a proof is
        // held at its end, a build by a transaction older than the change.
        let (held, go_on) = channel::<()>();
        let mut older = None;
        if change.name.is_none() {
            *coordinode_query::index::lifecycle::AFTER_PROOF.lock() =
                Some(Box::new(move || go_on.recv().unwrap_or_default()));
        } else {
            older = Some(db.begin_transaction().expect("begin"));
        }
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: Some(cancel.clone()),
            ..Default::default()
        };
        let Stopped { wait, rest, budget } = stopped(&db, &change, &options).expect("it stops");
        let waiting = budget.memory_used();
        let holders = Arc::strong_count(&budget);

        cancel.cancel();
        let ended = wait.outwait(&budget);
        assert!(
            matches!(ended, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "{what}: {ended:?}"
        );
        // The wait went with the names and what paid for them.
        let left = budget.memory_used();
        assert!(
            left <= waiting - change.names,
            "{what}: {left} of {waiting}"
        );
        assert!(Arc::strong_count(&budget) < holders, "{what}");
        // The rest holds the statement's session and plan, and no names.
        drop(rest);
        assert_eq!(Arc::strong_count(&budget), 1, "{what}: nothing holds on");
        assert!(budget.memory_used() <= left, "{what}");

        let after = catalog(&db, name);
        assert_ne!(after, before, "{what}: the change stands");
        assert_eq!(after.0, before.0, "{what}: Task implies what it did");
        drop(held);
        if let Some(older) = older {
            db.rollback_transaction(older).expect("roll back");
        }
    }
}
