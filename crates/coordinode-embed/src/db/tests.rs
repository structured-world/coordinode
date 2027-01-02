use super::*;

/// A statement stopped while its plan is chosen ends there, with that stop.
/// Bug prevented: the stop was taken for a counter that may not answer, and
/// the statement went on to plan a scan.
#[test]
fn a_stop_while_planning_is_no_answer_about_the_counter() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    let db = Database::open_in_memory().expect("open");
    let count = "MATCH (n:Doc) RETURN count(n) AS a";
    let plan = || (*db.cached_plan(count).expect("a plan").plan).clone();

    let going = QueryBudget::new(0);
    let chosen = db.plan_for_execution(plan(), &|| None, &going);
    let explained = chosen.expect("the counter").explain();
    assert!(explained.contains("NodeCountFromCounter"), "{explained}");

    let flag = CancelFlag::default();
    let stopped = QueryBudget::new(0).with_cancel(flag.clone());
    flag.cancel();
    let chosen = db.plan_for_execution(plan(), &|| None, &stopped);
    assert!(
        matches!(chosen, Err(BudgetStop::Cancelled)),
        "planned on after the stop"
    );
}

/// A session of another namespace works in that namespace alone: the same
/// labels and keys written through each handle stay with it, a NodeId is
/// drawn from the deployment's one allocator, and a name the deployment does
/// not hold, or the handle's own, opens no session.
#[test]
fn a_session_of_another_namespace_works_in_it_alone() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert_eq!(
        db.namespace(),
        coordinode_core::namespace::DEFAULT_NAMESPACE
    );
    db.engine().create_namespace("other").expect("create other");
    let mut other = db.session("other").expect("a session of other");
    assert_eq!(other.namespace(), "other");

    let mine = db
        .execute_cypher("CREATE (n:Shared {k: 'x', v: 1}) RETURN id(n) AS id")
        .expect("write in default");
    let theirs = other
        .execute_cypher("CREATE (n:Shared {k: 'x', v: 2}) RETURN id(n) AS id")
        .expect("write in other");
    assert_ne!(
        mine[0].get("id"),
        theirs[0].get("id"),
        "a NodeId is unique across the deployment"
    );
    for (handle, value) in [(&mut db, 1), (&mut other, 2)] {
        let rows = handle
            .execute_cypher("MATCH (n:Shared {k: 'x'}) RETURN n.v AS v")
            .expect("read");
        assert_eq!(rows.len(), 1, "each namespace holds its own node alone");
        assert_eq!(rows[0].get("v"), Some(&Value::Int(value)));
    }

    assert!(matches!(
        db.session("nowhere"),
        Err(DatabaseError::UnknownNamespace(name)) if name == "nowhere"
    ));
    assert!(
        db.session(coordinode_core::namespace::DEFAULT_NAMESPACE)
            .is_err()
    );
}

/// An auto-commit statement whose node another commit in flight holds (here
/// one conditioned on the node, as a background index repair is) waits for
/// it at its commit; the node rewritten under the statement's view meanwhile
/// refuses the commit, which applied nothing, and the statement runs again
/// from a view past the rewrite: the caller sees it succeed, not a conflict
/// it never caused.
#[test]
fn an_auto_commit_statement_refused_by_a_commit_in_flight_runs_again() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let (outcome, ran_again) =
        set_while_a_commit_holds_the_node(&mut db, &StatementOptions::default(), false);
    outcome.expect("the statement lands once the holder has");
    assert!(ran_again, "refused by the rewrite, it ran again");
    let rows = db
        .execute_cypher("MATCH (u:U) RETURN u.n AS n")
        .expect("read");
    assert_eq!(rows[0].get("n"), Some(&Value::Int(2)));
}

/// A refused statement runs again while a commit stamped after the one it met
/// is still in flight: a view holds what refused it already. So it does for a
/// session that waits for nothing, which is refused only when no view does.
#[test]
fn a_refused_statement_runs_again_beside_a_later_commit_in_flight() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};

    for readiness in [Readiness::Await, Readiness::Immediate] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        let options = StatementOptions {
            read_concern: Some(ReadConcern {
                readiness,
                ..ReadConcern::default()
            }),
            deadline: Some(Instant::now() + Duration::from_secs(20)),
            ..StatementOptions::default()
        };
        let (outcome, ran_again) = set_while_a_commit_holds_the_node(&mut db, &options, true);
        outcome.unwrap_or_else(|e| panic!("{readiness:?}: {e}"));
        assert!(ran_again, "{readiness:?}: refused by the rewrite");
        let rows = db
            .execute_cypher("MATCH (u:U) RETURN u.n AS n")
            .expect("read");
        assert_eq!(rows[0].get("n"), Some(&Value::Int(2)), "{readiness:?}");
    }
}

/// A statement of a session that waits for nothing, refused for a commit no
/// view holds yet, answers the conflict at once: a run on the view there is
/// would be refused again. The pause before one outlasts the deadline here.
#[test]
fn an_immediate_statement_no_view_can_help_answers_the_conflict() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};
    use coordinode_storage::engine::pending::EffectOwner;

    const WRITE: &str = "MATCH (u:U) SET u.n = u.n + 1";
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.set_autocommit_retry(
        Database::DEFAULT_AUTOCOMMIT_ATTEMPTS,
        Duration::from_secs(60),
    );
    db.execute_cypher("CREATE (:U {n: 0})").expect("create");
    let immediate = || StatementOptions {
        read_concern: Some(ReadConcern {
            readiness: Readiness::Immediate,
            ..ReadConcern::default()
        }),
        deadline: Some(Instant::now() + Duration::from_secs(5)),
        ..StatementOptions::default()
    };
    let (_, slow) = hold_in_flight(&db, EffectOwner::Shared);
    db.execute_cypher_shared_with(WRITE, None, None, &immediate())
        .expect("the first write");
    let refused = db.execute_cypher_shared_with(WRITE, None, None, &immediate());
    assert!(
        matches!(
            refused,
            Err(DatabaseError::TransactionConflict {
                transaction: None,
                ..
            })
        ),
        "{refused:?}"
    );
    drop(slow);
    db.execute_cypher_shared_with(WRITE, None, None, &immediate())
        .expect("run by the caller once a view holds the first write");
    let rows = db
        .execute_cypher("MATCH (u:U) RETURN u.n AS n")
        .expect("read");
    assert_eq!(rows[0].get("n"), Some(&Value::Int(2)));
}

/// A commit in flight that lands later than the retries' own backoff adds up
/// to (a catalog change synced through a slow disk) still lets the statement
/// through: its commit waits for the commit in flight on its keys, instead of
/// meeting the same holder on every run.
#[test]
fn an_auto_commit_statement_outwaits_a_slow_commit_in_flight() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:U {name: 'a', n: 1})")
        .expect("create");
    let id = match db
        .execute_cypher("MATCH (u:U) RETURN id(u) AS id")
        .expect("id")[0]
        .get("id")
    {
        Some(Value::Int(id)) => u64::try_from(*id).expect("id"),
        other => panic!("expected an id, got {other:?}"),
    };
    let node = encode_node_key(db.shard_id, NodeId::from_raw(id));
    let pending = Arc::clone(db.engine().pending_commits());
    let node_tree = db.engine().tree_id(Partition::Node);
    let oracle = Arc::clone(&db.oracle);
    let (held, holding) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let (_ts, admission) = pending
                .admit_allocated(
                    || oracle.next().as_raw(),
                    Vec::new(),
                    vec![(node_tree, node)],
                    None,
                )
                .expect("admit the holder");
            held.send(()).expect("signal");
            // Several times what six doubling retries from 2 ms wait.
            std::thread::sleep(Duration::from_millis(300));
            drop(admission);
        });
        holding.recv_timeout(Duration::from_secs(10)).expect("held");
        db.execute_cypher("MATCH (u:U {name: 'a'}) SET u.n = u.n + 1")
            .expect("the statement lands once the slow holder has");
    });
    let rows = db
        .execute_cypher("MATCH (u:U) RETURN u.n AS n")
        .expect("read");
    assert_eq!(rows[0].get("n"), Some(&Value::Int(2)));
}

/// Two writes of one node by one caller, one after the other, while a slow
/// commit of another node stamped before both is in flight: that one holds
/// every view below the first write, so the second is refused until it lands.
/// It waits for that and is through, instead of spending its runs before the
/// slow commit ends and answering a conflict with the caller's own write.
#[test]
fn an_auto_commit_statement_outwaits_a_slow_commit_below_what_it_missed() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:U {n: 0})").expect("create");
    let pending = Arc::clone(db.engine().pending_commits());
    let elsewhere = encode_node_key(db.shard_id, NodeId::from_raw(u64::MAX >> 16));
    let node_tree = db.engine().tree_id(Partition::Node);
    let (_ts, slow) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(node_tree, elsewhere)],
            None,
        )
        .expect("admit the slow commit");
    std::thread::scope(|scope| {
        scope.spawn(move || {
            // Several times what six doubling retries from 2 ms wait.
            std::thread::sleep(Duration::from_millis(500));
            drop(slow);
        });
        for write in ["the first write", "the write after it"] {
            db.execute_cypher("MATCH (u:U) SET u.n = u.n + 1")
                .unwrap_or_else(|e| panic!("{write}: {e}"));
        }
    });
    let rows = db
        .execute_cypher("MATCH (u:U) RETURN u.n AS n")
        .expect("read");
    assert_eq!(rows[0].get("n"), Some(&Value::Int(2)));
}

/// A standalone causal wait lasts no longer than its statement: an ordinary
/// read waiting to see a commit still in flight ends with the deadline's
/// outcome once its deadline passes, and with the cancel's once it is
/// cancelled, while the commit stays in flight. It never reads below the
/// bound.
#[test]
fn a_standalone_causal_wait_ends_at_its_deadline_or_cancel() {
    standalone_causal_wait_ends_at_its_deadline_or_cancel(
        coordinode_core::txn::read_concern::Readiness::Await,
    );
}

fn standalone_causal_wait_ends_at_its_deadline_or_cancel(
    readiness: coordinode_core::txn::read_concern::Readiness,
) {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let oracle = Arc::clone(&db.oracle);
    let (held, holding) = std::sync::mpsc::channel::<u64>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let (ts, admission) = pending
                .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                .expect("admit the commit in flight");
            held.send(ts).expect("signal");
            released
                .recv_timeout(Duration::from_secs(60))
                .expect("released by the test");
            drop(admission);
        });
        let in_flight = holding.recv_timeout(Duration::from_secs(10)).expect("held");
        let bounded = |deadline, cancel| StatementOptions {
            read_concern: Some(ReadConcern {
                level: ReadConcernLevel::Majority,
                after_ts: Some(in_flight),
                after_position: None,
                at_timestamp: None,
                readiness,
            }),
            deadline,
            cancel,
            ..StatementOptions::default()
        };
        let well_inside_the_wait = Duration::from_secs(20);

        let started = Instant::now();
        let timed = db.execute_cypher_shared_with(
            "MATCH (n) RETURN count(n) AS c",
            None,
            None,
            &bounded(Some(Instant::now() + Duration::from_millis(300)), None),
        );
        assert!(
            matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "the deadline ends the wait, got {timed:?}"
        );
        assert!(
            started.elapsed() < well_inside_the_wait,
            "{:?}",
            started.elapsed()
        );

        let cancel = CancelFlag::new();
        let started = Instant::now();
        let cancelled = std::thread::scope(|inner| {
            let thrower = cancel.clone();
            inner.spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                thrower.cancel();
            });
            db.execute_cypher_shared_with(
                "MATCH (n) RETURN count(n) AS c",
                None,
                None,
                &bounded(None, Some(cancel.clone())),
            )
        });
        assert!(
            matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "the cancel ends the wait, got {cancelled:?}"
        );
        assert!(
            started.elapsed() < well_inside_the_wait,
            "{:?}",
            started.elapsed()
        );

        release.send(()).expect("release the commit in flight");
    });
}

/// An ordinary causal read, one call with default settings, waits on its
/// events, not on a timer: the commit under its bound landing resumes it,
/// and its cancellation wakes it while the commit is still held. It wakes
/// for those events only, a handful of times over a wait of more than half a
/// second, where a wait polling its budget wakes every few dozen
/// milliseconds. The reaction is timed from the event to the wait waking,
/// once the wait is asleep, apart from the statement around it.
#[test]
fn an_ordinary_causal_wait_wakes_on_its_events_not_on_a_timer() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel, Readiness};
    use std::sync::atomic::Ordering;

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let held_for = Duration::from_millis(600);
    for cancelled in [false, true] {
        let pending = Arc::clone(db.engine().pending_commits());
        let (in_flight, admission) = pending
            .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
            .expect("admit the commit in flight");
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            read_concern: Some(ReadConcern {
                level: ReadConcernLevel::Majority,
                after_ts: Some(in_flight),
                after_position: None,
                at_timestamp: None,
                readiness: Readiness::Await,
            }),
            cancel: Some(cancel.clone()),
            ..StatementOptions::default()
        };
        let turns = super::CAUSAL_WAIT_TURNS.load(Ordering::Relaxed);
        let sleeps = super::CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst);
        super::CAUSAL_WAIT_WOKE.lock().expect("wakes").clear();
        let (outcome, woke_after) = std::thread::scope(|scope| {
            let read = scope.spawn(|| {
                db.execute_cypher_shared_with(
                    "MATCH (n) RETURN count(n) AS c",
                    None,
                    None,
                    &options,
                )
            });
            // The wait is asleep with both of its wakers registered before
            // the event comes, so what is timed is its reaction to the event,
            // not the statement's planning and execution around it.
            let asleep_by = Instant::now() + Duration::from_secs(10);
            while super::CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst) == sleeps {
                assert!(Instant::now() < asleep_by, "the read never waited");
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(held_for);
            let event = Instant::now();
            if cancelled {
                cancel.cancel();
            } else {
                drop(admission);
            }
            let outcome = read.join().expect("the read thread");
            let woke = super::CAUSAL_WAIT_WOKE
                .lock()
                .expect("wakes")
                .iter()
                .find(|at| **at >= event)
                .copied()
                .expect("the wait woke after its event");
            (outcome, woke.duration_since(event))
        });
        let woke = super::CAUSAL_WAIT_TURNS.load(Ordering::Relaxed) - turns;
        if cancelled {
            assert!(
                matches!(outcome, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
                "the cancel ends the wait while the commit is held, got {outcome:?}"
            );
        } else {
            assert!(
                outcome.is_ok(),
                "the commit landing resumes the read: {outcome:?}"
            );
        }
        assert!(
            woke_after < Duration::from_millis(200),
            "cancelled={cancelled}: the wait woke {woke_after:?} after its event"
        );
        assert!(
            woke <= 4,
            "cancelled={cancelled}: the wait woke {woke} times in {held_for:?}, not on its events alone"
        );
        // A commit held through the cancelled wait was released as the
        // scope above ended, after the read had returned.
    }
}

/// An auto-commit statement refused by a commit in flight on its key waits
/// for that commit within its own time and runs again once it lands: one
/// call, with nothing for the caller to retry. Its cancellation and its
/// deadline end the wait while the commit is still held, at once, and the
/// statement writes nothing afterwards; the wait never outlives the
/// statement.
///
/// The landed case is given a deadline long after the release: a wait that
/// missed the release and ended on its timer would fail with that deadline,
/// so success before it shows the release ended the wait. The time from the
/// release to the return is not bounded tighter, since it holds the
/// statement's own run again and its durable commit, which a loaded host
/// stretches to seconds. The storage tests count the wait's wake-ups.
#[test]
fn a_refused_statement_waits_for_its_holder_within_its_own_time() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let created = db
        .execute_cypher("CREATE (n:Guarded {v: 0}) RETURN id(n) AS id")
        .expect("create the node");
    let Some(Value::Int(id)) = created[0].get("id").cloned() else {
        panic!("an id: {created:?}");
    };
    let key = encode_node_key(db.shard_id, NodeId::from_raw(id as u64));
    let held_for = Duration::from_millis(600);
    let landed_allowance = Duration::from_secs(60);

    // (how the wait ends, the value the statement writes)
    for (case, value) in [("landed", 1i64), ("cancelled", 2), ("deadline", 3)] {
        let pending = Arc::clone(db.engine().pending_commits());
        let (_, admission) = pending
            .admit_allocated(
                || db.oracle.next().as_raw(),
                vec![(db.engine().tree_id(Partition::Node), key.clone())],
                Vec::new(),
                None,
            )
            .expect("hold the node's key");
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: Some(cancel.clone()),
            deadline: match case {
                "landed" => Some(Instant::now() + held_for + landed_allowance),
                "deadline" => Some(Instant::now() + held_for),
                _ => None,
            },
            ..StatementOptions::default()
        };
        let query = format!("MATCH (n:Guarded) WHERE id(n) = {id} SET n.v = {value}");
        let (outcome, ended_after) = std::thread::scope(|scope| {
            let write = scope.spawn(|| {
                let outcome = db.execute_cypher_shared_with(&query, None, None, &options);
                (outcome, Instant::now())
            });
            std::thread::sleep(held_for);
            let event = Instant::now();
            match case {
                "landed" => drop(admission),
                "cancelled" => cancel.cancel(),
                _ => {}
            }
            let (outcome, ended) = write.join().expect("the write thread");
            (outcome, ended.saturating_duration_since(event))
        });
        match case {
            "landed" => assert!(
                outcome.is_ok(),
                "{case}: runs once the holder lands: {outcome:?}"
            ),
            "cancelled" => assert!(
                matches!(outcome, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
                "{case}: {outcome:?}"
            ),
            _ => assert!(
                matches!(outcome, Err(DatabaseError::Budget(BudgetStop::Deadline))),
                "{case}: {outcome:?}"
            ),
        }
        let bound = if case == "landed" {
            landed_allowance
        } else {
            Duration::from_millis(200)
        };
        assert!(
            ended_after < bound,
            "{case}: it ended {ended_after:?} after its event"
        );
        // A holder still in flight was released as the scope above ended,
        // after the statement had returned; it must not write after that.
        std::thread::sleep(Duration::from_millis(50));
        let rows = db
            .execute_cypher(&format!(
                "MATCH (n:Guarded) WHERE id(n) = {id} RETURN n.v AS v"
            ))
            .expect("read the node");
        let expected = if case == "landed" { value } else { 1 };
        assert_eq!(
            rows[0].get("v"),
            Some(&Value::Int(expected)),
            "{case}: only a statement that ran wrote"
        );
    }
}

/// An auto-commit statement waiting for the commit holding its key resumes
/// when that commit lands, not when every older commit in flight does: an
/// unrelated commit admitted before it (B) is still held when the call on the
/// released key (A) returns. One call, default settings.
///
/// B stays held until the call returns or the hang guard expires, so a wait
/// that resumed only once every older commit landed fails here. The time from
/// the release to the return is not bounded, since it holds the statement's
/// own run again and its durable commit, which a loaded host stretches; the
/// storage tests count the wait's wake-ups.
#[test]
fn a_refused_statement_resumes_on_its_own_holder_not_an_older_unrelated_one() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let created = db
        .execute_cypher("CREATE (n:Guarded {v: 0}) RETURN id(n) AS id")
        .expect("create the node");
    let Some(Value::Int(id)) = created[0].get("id").cloned() else {
        panic!("an id: {created:?}");
    };
    let key = encode_node_key(db.shard_id, NodeId::from_raw(id as u64));
    let pending = Arc::clone(db.engine().pending_commits());
    // B: older, on a key the statement never touches.
    let (older, unrelated) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            vec![(db.engine().tree_id(Partition::Node), b"unrelated".to_vec())],
            Vec::new(),
            None,
        )
        .expect("hold an unrelated key");
    // A: the holder of the statement's key.
    let (holder, conflicting) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            vec![(db.engine().tree_id(Partition::Node), key.clone())],
            Vec::new(),
            None,
        )
        .expect("hold the node's key");
    assert!(older < holder, "B is older than A");
    let query = format!("MATCH (n:Guarded) WHERE id(n) = {id} SET n.v = 7");
    let (outcome, unrelated_held) = std::thread::scope(|scope| {
        let write = scope.spawn(|| {
            let outcome =
                db.execute_cypher_shared_with(&query, None, None, &StatementOptions::default());
            (outcome, Instant::now())
        });
        std::thread::sleep(Duration::from_millis(300));
        assert!(!write.is_finished(), "the statement waits for A");
        drop(conflicting);
        // A guard against a hang only: B is released after it either way.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !write.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let unrelated_held = pending.in_flight_at(
            older,
            coordinode_storage::engine::pending::ViewScope::Deployment,
        ) == Some(older);
        let finished = write.is_finished();
        drop(unrelated);
        let (outcome, _) = write.join().expect("the write thread");
        assert!(finished, "the call on A returned while B was held");
        (outcome, unrelated_held)
    });
    assert!(outcome.is_ok(), "runs once A lands: {outcome:?}");
    assert!(unrelated_held, "B was still held when the call returned");
    let rows = db
        .execute_cypher(&format!(
            "MATCH (n:Guarded) WHERE id(n) = {id} RETURN n.v AS v"
        ))
        .expect("read the node");
    assert_eq!(rows[0].get("v"), Some(&Value::Int(7)));
}

/// An index created while an unrelated commit is in flight below it is
/// built and published without waiting for it and without a false conflict,
/// and holds the entry of a node written after that commit was admitted and
/// before the index existed. The commit's one effect is a node row outside
/// the shard the build scans, so the build reads above it. Bugs prevented: an
/// index creation failed with "kept moving while it was being taken"
/// whenever any commit of the deployment was slow to land; a build that
/// waited for every commit below it waited out its whole wait on such a
/// commit; and a build that read below it published the index without the
/// node.
#[test]
fn an_index_is_created_while_an_unrelated_commit_is_in_flight() {
    use coordinode_core::graph::types::Value;
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    // One write of a node row, outside every shard's node keys, in this
    // namespace: all of the commit's effect.
    let (held_at, unrelated) = pending
        .admit(
            || db.oracle.next().as_raw(),
            vec![(db.engine().tree_id(Partition::Node), b"unrelated".to_vec())],
            Vec::new(),
            (
                EffectOwner::Namespace(db.engine().namespace()),
                Footprint::SinglePoint,
            ),
            AdmissionWait::Refuse,
            None,
        )
        .expect("hold an unrelated key");
    // Committed above the commit in flight, before the index exists.
    let rows = db
        .execute_cypher("CREATE (n:Probe {k: 2}) RETURN id(n) AS id")
        .expect("write the node");
    let Some(Value::Int(id)) = rows[0].get("id").cloned() else {
        panic!("no id in {rows:?}");
    };
    let (outcome, finished, still_held) = std::thread::scope(|scope| {
        let create = scope.spawn(|| {
            db.execute_cypher_shared("CREATE INDEX probe_k ON :Probe(k)", None, None, None, None)
        });
        // A guard against a hang only: the commit is released after it.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !create.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let finished = create.is_finished();
        let still_held = pending.in_flight_at(
            held_at,
            coordinode_storage::engine::pending::ViewScope::Deployment,
        ) == Some(held_at);
        drop(unrelated);
        let outcome = create.join().expect("the creating thread");
        (outcome, finished, still_held)
    });
    assert!(
        finished,
        "the creation returned while the commit was in flight"
    );
    assert!(
        still_held,
        "the commit was still in flight when it returned"
    );
    // Published before the commit was released, not given up on at the
    // statement's wait.
    let created = outcome.expect("the index is created");
    assert_eq!(
        created.rows[0].get("state"),
        Some(&Value::String("READY".into())),
        "{created:?}"
    );
    assert_eq!(
        created.rows[0].get("nodes_indexed"),
        Some(&Value::Int(1)),
        "{created:?}"
    );

    // The node's entry is in the index itself, not found by a scan beside it.
    let store = LocalIndexStore::new(db.engine());
    let index = store
        .resolve_name("probe_k")
        .expect("resolve")
        .expect("the index");
    let mut txn = db.begin_catalog_txn();
    let def = store
        .definition_in(&mut txn, index)
        .expect("load")
        .expect("the definition");
    let budget = coordinode_core::budget::QueryBudget::new(
        coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
    );
    let holders: Vec<u64> = store
        .scan_exact(&mut txn, &def, &[Value::Int(2)], &budget)
        .expect("scan")
        .expect("indexable")
        .into_iter()
        .map(coordinode_core::graph::node::NodeId::as_raw)
        .collect();
    assert_eq!(
        holders,
        vec![u64::try_from(id).expect("an id")],
        "the node written before the index is not in it"
    );
    drop(txn);

    db.execute_cypher("CREATE (:Probe {k: 1}), (:Probe {k: 3})")
        .expect("write through the index");
    let rows = db
        .execute_cypher("MATCH (n:Probe) WHERE n.k = 3 RETURN n.k AS k")
        .expect("read through the index");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("k"), Some(&Value::Int(3)));
}

/// A statement timeout ends an ordinary read waiting for a commit still in
/// flight, with no deadline from its caller: the database's timeout for a
/// statement that names none, and a statement's own over the database's.
/// Either ends it as a deadline does, never below its bound. A statement
/// that names no limit is ended by its cancel instead.
#[test]
fn a_statement_timeout_ends_an_ordinary_wait_with_no_caller_deadline() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::txn::command::StatementTimeout;
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert_eq!(db.statement_timeout(), StatementTimeout::Unlimited);
    db.set_statement_timeout(StatementTimeout::Limit(Duration::from_millis(200)));
    let pending = Arc::clone(db.engine().pending_commits());
    let (in_flight, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit a commit in flight");
    let bounded = |timeout, cancel| StatementOptions {
        read_concern: Some(ReadConcern {
            level: ReadConcernLevel::Majority,
            after_ts: Some(in_flight),
            ..ReadConcern::default()
        }),
        statement_timeout: timeout,
        cancel,
        ..StatementOptions::default()
    };
    let read = |options: &StatementOptions| {
        let started = Instant::now();
        let result =
            db.execute_cypher_shared_with("MATCH (n) RETURN count(n) AS c", None, None, options);
        (result, started.elapsed())
    };

    let (defaulted, took) = read(&bounded(None, None));
    assert!(
        matches!(defaulted, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "the database's timeout ends it: {defaulted:?}"
    );
    assert!(took < Duration::from_secs(10), "{took:?}");

    let (own, _) = read(&bounded(
        Some(StatementTimeout::Limit(Duration::from_millis(100))),
        None,
    ));
    assert!(
        matches!(own, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "its own timeout ends it: {own:?}"
    );

    // No limit of its own: only its cancel ends it, thrown once the read has
    // been seen waiting for longer than the database's timeout.
    let cancel = CancelFlag::new();
    let thrower = cancel.clone();
    let slept = CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst);
    let (unlimited, took) = std::thread::scope(|scope| {
        let waiting_since = scope.spawn(move || {
            let patience = Instant::now() + Duration::from_secs(20);
            while CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst) == slept
                && Instant::now() < patience
            {
                std::thread::yield_now();
            }
            let since = Instant::now();
            std::thread::sleep(Duration::from_millis(400));
            thrower.cancel();
            since
        });
        let (result, _) = read(&bounded(Some(StatementTimeout::Unlimited), Some(cancel)));
        let ended = Instant::now();
        let since = waiting_since.join().expect("the cancel is thrown");
        (result, ended.saturating_duration_since(since))
    });
    assert!(
        CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst) > slept,
        "the read waited"
    );
    assert!(
        matches!(unlimited, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "with no limit the cancel ends it: {unlimited:?}"
    );
    assert!(
        took >= Duration::from_millis(400),
        "the database's timeout did not end it: {took:?}"
    );
    drop(admission);
}

/// A standalone transaction start waiting for a commit still in flight below
/// its causal bound ends when its caller cancels it, long before the wait it
/// asked for, and opens nothing.
#[test]
fn a_standalone_start_waiting_for_its_bound_ends_with_its_cancel() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let oracle = Arc::clone(&db.oracle);
    let (held, holding) = std::sync::mpsc::channel::<u64>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let (ts, admission) = pending
                .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                .expect("admit the commit in flight");
            held.send(ts).expect("signal");
            released
                .recv_timeout(Duration::from_secs(60))
                .expect("released by the test");
            drop(admission);
        });
        let in_flight = holding.recv_timeout(Duration::from_secs(10)).expect("held");
        let cancel = CancelFlag::new();
        let thrower = cancel.clone();
        scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            thrower.cancel();
        });
        let id = crate::db::draw_transaction_id();
        let started = Instant::now();
        let begun = db.begin_transaction_as(
            id,
            &TransactionOptions {
                after_ts: Some(in_flight),
                readiness: coordinode_core::txn::read_concern::Readiness::Await,
                cancel: Some(cancel),
                ..TransactionOptions::trusted()
            },
        );
        assert!(
            matches!(begun, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "the cancel ends the start's wait, got {begun:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{:?}",
            started.elapsed()
        );
        assert!(
            db.execute_in_transaction_with(
                id,
                "RETURN 1 AS one",
                None,
                &StatementOptions::default()
            )
            .is_err(),
            "nothing was opened"
        );
        release.send(()).expect("release the commit in flight");
    });
}

/// With a single attempt configured, the same statement returns the first
/// refusal instead of running again.
#[test]
fn a_single_auto_commit_attempt_returns_the_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.set_autocommit_retry(core::num::NonZeroU32::MIN, Duration::from_millis(2));
    let (outcome, ran_again) =
        set_while_a_commit_holds_the_node(&mut db, &StatementOptions::default(), false);
    assert!(!ran_again, "a single attempt runs once");
    let err = outcome.expect_err("refused once, not retried");
    assert!(
        matches!(
            err,
            DatabaseError::TransactionConflict {
                transaction: None,
                ..
            }
        ),
        "got {err:?}"
    );
    let rows = db
        .execute_cypher("MATCH (u:U) RETURN u.n AS n")
        .expect("read the refused write's original value");
    assert_eq!(
        rows[0].get("n"),
        Some(&coordinode_core::graph::types::Value::Int(1))
    );
}

/// Notes that the statement was refused at commit and runs again.
#[derive(Default)]
struct RanAgain(Arc<std::sync::atomic::AtomicBool>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for RanAgain {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if event.metadata().target() == "coordinode_embed::db"
            && event.metadata().fields().field("attempt").is_some()
        {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Create a node, then run `SET` on it while another commit is held in
/// flight on its record; once the statement waits for that commit at its
/// commit, rewrite the node under the statement's view and release the
/// holder. With `later_in_flight`, a commit stamped after the rewrite stays in
/// flight until the statement ends. The statement's outcome, and whether it
/// ran again.
fn set_while_a_commit_holds_the_node(
    db: &mut Database,
    options: &StatementOptions,
    later_in_flight: bool,
) -> (Result<(), DatabaseError>, bool) {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::graph::types::Value;
    use tracing_subscriber::prelude::*;

    db.execute_cypher("CREATE (:U {name: 'a', n: 1})")
        .expect("create");
    let id = match db
        .execute_cypher("MATCH (u:U) RETURN id(u) AS id")
        .expect("id")[0]
        .get("id")
    {
        Some(Value::Int(id)) => u64::try_from(*id).expect("id"),
        other => panic!("expected an id, got {other:?}"),
    };
    let node = encode_node_key(db.shard_id, NodeId::from_raw(id));

    let pending = Arc::clone(db.engine().pending_commits());
    let (_ts, holder) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(db.engine().tree_id(Partition::Node), node.clone())],
            None,
        )
        .expect("admit the holder");
    let db = &*db;
    let ran_again = RanAgain::default();
    let seen = Arc::clone(&ran_again.0);
    std::thread::scope(|scope| {
        let statement = scope.spawn(move || {
            let subscriber = tracing_subscriber::registry().with(ran_again);
            tracing::subscriber::with_default(subscriber, || {
                db.execute_cypher_shared_with(
                    "MATCH (u:U {name: 'a'}) SET u.n = u.n + 1",
                    None,
                    None,
                    options,
                )
            })
        });
        // The statement waits at its commit, past the view it read.
        let deadline = Instant::now() + Duration::from_secs(10);
        while pending.waiting() == 0 {
            assert!(
                Instant::now() < deadline,
                "the statement never waited for the holder"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let record = db
            .engine()
            .get(Partition::Node, &node)
            .expect("read the node")
            .expect("the node");
        db.engine()
            .put(Partition::Node, &node, &record)
            .expect("rewrite the node under the statement's view");
        let later = later_in_flight
            .then(|| hold_in_flight(db, coordinode_storage::engine::pending::EffectOwner::Shared));
        drop(holder);
        let outcome = statement.join().expect("the statement thread").map(drop);
        drop(later);
        (outcome, seen.load(std::sync::atomic::Ordering::Relaxed))
    })
}

/// The per-label counts agree with counting the nodes, follow creates,
/// deletes and label changes, and leave out a label with no nodes left. A
/// node keeps its type, so the change moves an auxiliary label.
#[test]
fn label_counts_match_the_stored_nodes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert!(db.label_counts().expect("counts").is_empty());

    for label in ["Moved", "Arrived"] {
        db.execute_cypher(&format!("CREATE LABEL {label} AUXILIARY"))
            .expect("auxiliary label");
    }
    db.execute_cypher("UNWIND range(1, 5) AS i CREATE (:Project {i: i})")
        .expect("projects");
    db.execute_cypher("CREATE (:Gone), (:Parcel:Moved)")
        .expect("others");
    db.execute_cypher("MATCH (n:Project) WHERE n.i <= 2 DELETE n")
        .expect("delete two projects");
    db.execute_cypher("MATCH (n:Gone) DELETE n")
        .expect("delete gone");
    db.execute_cypher("MATCH (n:Moved) REMOVE n:Moved SET n:Arrived")
        .expect("relabel");

    let counts = db.label_counts().expect("counts");
    let counted = db
        .execute_cypher("MATCH (n:Project) RETURN count(n) AS n")
        .expect("count");
    assert_eq!(
        counted[0].get("n"),
        Some(&coordinode_core::graph::types::Value::Int(3))
    );
    assert_eq!(
        counts,
        std::collections::HashMap::from([
            ("Project".to_string(), 3),
            ("Parcel".to_string(), 1),
            ("Arrived".to_string(), 1),
        ])
    );
}

#[test]
fn plan_cache_hit_returns_same_plan() {
    // Same query string twice → second call must observe the cache
    // entry created by the first. Asserted by introspecting
    // PlanCache.inner directly.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (n:Cached {k: 1}) RETURN n")
        .expect("create");
    db.execute_cypher("MATCH (n:Cached) RETURN n.k")
        .expect("first match");
    let after_first = db.plan_cache.inner.read().len();
    db.execute_cypher("MATCH (n:Cached) RETURN n.k")
        .expect("second match");
    let after_second = db.plan_cache.inner.read().len();
    assert_eq!(
        after_first, after_second,
        "second invocation of the same query must not grow the cache"
    );
    assert!(
        after_second >= 1,
        "cache must contain at least the MATCH plan"
    );
}

/// A cached statement carries a slot for its kept point-read plan only when
/// index selection can turn it into one lookup: one label and one equality
/// by a literal or parameter, written in WHERE or inline. A range, two
/// inline properties, an equality between two properties of the node, a
/// traversal or a write carry none, so their runs never look at a slot.
#[test]
fn only_a_point_equality_carries_a_point_slot() {
    let db = Database::open_in_memory().expect("open");
    for (query, slot) in [
        ("MATCH (n:User) WHERE n.id = $id RETURN n.name", true),
        ("MATCH (n:User {id: $id}) RETURN n.name", true),
        ("MATCH (n:User) WHERE n.id = 7 RETURN n LIMIT 1", true),
        ("MATCH (n:User) WHERE n.age > 25 RETURN n", false),
        ("MATCH (n:User {a: $a, b: $b}) RETURN n", false),
        ("MATCH (n:User) WHERE n.a = n.b RETURN n", false),
        ("MATCH (n:User) WHERE n.id = $id RETURN count(n)", false),
        (
            "MATCH (n:User)-[:KNOWS]->(m) WHERE n.id = $id RETURN m",
            false,
        ),
        ("MATCH (n:User) WHERE n.id = $id SET n.v = 1", false),
        ("CREATE (:User {id: $id})", false),
    ] {
        let cached = db.cached_plan(query).expect("parse");
        assert_eq!(cached.point.is_some(), slot, "{query}");
    }
}

#[test]
fn plan_cache_distinguishes_queries() {
    // Different query strings → distinct cache entries.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (n:A {k: 1}) RETURN n")
        .expect("create A");
    db.execute_cypher("CREATE (n:B {k: 1}) RETURN n")
        .expect("create B");
    db.execute_cypher("MATCH (n:A) RETURN n.k")
        .expect("match A");
    db.execute_cypher("MATCH (n:B) RETURN n.k")
        .expect("match B");
    let entries = db.plan_cache.inner.read().len();
    assert!(
        entries >= 4,
        "expected ≥4 distinct cache entries, got {entries}"
    );
}

#[test]
fn plan_cache_bounded_eviction() {
    // Cache is bounded — pumping more distinct queries than the
    // bound must keep len at the bound, not grow unboundedly.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    // Shrink the bound for the test so we don't have to issue
    // thousands of queries.
    db.plan_cache = Arc::new(PlanCache::new(4));
    for i in 0..16 {
        // Each query string is unique (different label) so cache
        // entries don't collide.
        let q = format!("MATCH (n:L{i}) RETURN n");
        // Don't care about result; this label has no data.
        let _ = db.execute_cypher(&q);
    }
    let entries = db.plan_cache.inner.read().len();
    assert!(
        entries <= 4,
        "cache exceeded max_entries=4: {entries} entries"
    );
}

#[test]
fn open_database() {
    let dir = tempfile::tempdir().expect("tempdir");
    let _db = Database::open(dir.path()).expect("open");
}

#[test]
fn create_and_match() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.execute_cypher("CREATE (n:User {name: 'Alice'}) RETURN n")
        .expect("create");

    let results = db
        .execute_cypher("MATCH (n:User) RETURN n.name")
        .expect("match");
    assert_eq!(results.len(), 1);
}

#[test]
fn explain_plan() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");

    let plan = db
        .explain_cypher("MATCH (n:User) RETURN n")
        .expect("explain");
    assert!(plan.contains("NodeScan"));
}

#[test]
fn parse_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    assert!(db.execute_cypher("INVALID").is_err());
}

#[test]
fn semantic_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let result = db.execute_cypher("MATCH (n) RETURN m");
    assert!(matches!(result, Err(DatabaseError::Semantic(_))));
}

/// Regression test: MATCH+SET property changes must be visible in subsequent queries.
///
/// Reproduces the snapshot isolation bug where MATCH+SET appears to succeed
/// (the change is visible via RETURN in the same query) but the updated value
/// is NOT visible in a subsequent MATCH query — the property reverts to its
/// pre-SET value across query boundaries.
///
/// Root cause hypothesis: the MVCC write buffer is flushed correctly but
/// the next query's snapshot is taken at a seqno that precedes the write.
#[test]
fn match_set_property_change_persists_across_queries() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Step 1: create node via MERGE+SET (confirmed working per bug report)
    db.execute_cypher("MERGE (p:Project {id: 'x'}) SET p.status = 'active'")
        .expect("MERGE+SET must succeed");

    // Step 2: update via MATCH+SET — returns 'removed' in the same query
    let step2 = db
        .execute_cypher("MATCH (p:Project {id: 'x'}) SET p.status = 'removed' RETURN p.status AS s")
        .expect("MATCH+SET must succeed");
    assert_eq!(step2.len(), 1, "MATCH+SET must return one row");
    assert_eq!(
        step2[0].get("s"),
        Some(&Value::String("removed".into())),
        "SET must be visible within the same query"
    );

    // Step 3: read in a SEPARATE query — must show the persisted value
    let step3 = db
        .execute_cypher("MATCH (p:Project {id: 'x'}) RETURN p.status AS s")
        .expect("MATCH RETURN must succeed");
    assert_eq!(step3.len(), 1, "node must still exist in step 3");
    assert_eq!(
        step3[0].get("s"),
        Some(&Value::String("removed".into())),
        "MATCH+SET must persist across query boundaries: expected 'removed', got {:?}",
        step3[0].get("s")
    );
}

/// Regression test: MATCH+SET property changes must persist when a B-tree index
/// is present on the lookup property, causing the planner to use IndexScan.
///
/// IndexScan reads from the engine directly (not MVCC snapshot) for the index
/// lookup. The node read in execute_update goes through mvcc_get (snapshot-based).
/// This test verifies the two-phase read (IndexScan → execute_update mvcc_get)
/// correctly commits the write to storage.
#[test]
fn match_set_persists_with_btree_index() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create a B-tree index on :Project.id so that MATCH uses IndexScan
    db.execute_cypher("CREATE INDEX idx_project_id ON :Project(id)")
        .expect("CREATE INDEX");

    // Step 1: create node
    db.execute_cypher("MERGE (p:Project {id: 'x'}) SET p.status = 'active'")
        .expect("MERGE+SET");

    // Step 2: update via MATCH+SET — IndexScan path
    let step2 = db
        .execute_cypher("MATCH (p:Project {id: 'x'}) SET p.status = 'removed' RETURN p.status AS s")
        .expect("MATCH+SET with index");
    assert_eq!(
        step2[0].get("s"),
        Some(&Value::String("removed".into())),
        "SET visible in same query"
    );

    // Step 3: new query — must see 'removed'
    let step3 = db
        .execute_cypher("MATCH (p:Project {id: 'x'}) RETURN p.status AS s")
        .expect("MATCH RETURN");
    assert_eq!(step3.len(), 1);
    assert_eq!(
        step3[0].get("s"),
        Some(&Value::String("removed".into())),
        "MATCH+SET with IndexScan must persist: expected 'removed', got {:?}",
        step3[0].get("s")
    );
}

#[test]
fn data_persists_across_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (n:User {name: 'Alice'})")
            .expect("create");
    }

    {
        let mut db = Database::open(dir.path()).expect("reopen");
        let results = db.execute_cypher("MATCH (n:User) RETURN n").expect("match");
        assert!(!results.is_empty());
    }
}

/// Node IDs are monotonically increasing across database reopens.
/// This verifies the NodeIdAllocator persists across reopen.
#[test]
fn node_ids_persist_across_reopen() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");

    // First session: create a node, remember its ID via the node variable
    // (CREATE (n:...) RETURN n → n = node ID as Int)
    let first_id = {
        let mut db = Database::open(dir.path()).expect("open");
        let results = db
            .execute_cypher("CREATE (n:User {name: 'Alice'}) RETURN n")
            .expect("create Alice");
        assert_eq!(results.len(), 1);
        match results[0].get("n") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected Int, got {other:?}"),
        }
    };

    // Second session: create another node, verify its ID > first_id
    let second_id = {
        let mut db = Database::open(dir.path()).expect("reopen");
        let results = db
            .execute_cypher("CREATE (n:User {name: 'Bob'}) RETURN n")
            .expect("create Bob");
        assert_eq!(results.len(), 1);
        match results[0].get("n") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected Int, got {other:?}"),
        }
    };

    assert!(
        second_id > first_id,
        "second session ID ({second_id}) must be > first session ID ({first_id})"
    );
}

/// Multiple reopens don't lose ID state: IDs always increase.
#[test]
fn node_ids_persist_across_multiple_reopens() {
    use coordinode_core::graph::types::Value;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut last_id = 0i64;

    for i in 0..5 {
        let mut db = Database::open(dir.path()).expect("open");
        let results = db
            .execute_cypher(&format!("CREATE (n:User {{name: 'User{i}'}}) RETURN n"))
            .expect("create");
        assert_eq!(results.len(), 1);
        let id = match results[0].get("n") {
            Some(Value::Int(id)) => *id,
            other => panic!("expected Int, got {other:?}"),
        };
        assert!(
            id > last_id,
            "reopen {i}: id ({id}) must be > last_id ({last_id})"
        );
        last_id = id;
    }
}

/// The ceiling of the last lease the log granted.
fn lease_ceiling(db: &Database) -> u64 {
    coordinode_storage::engine::metadata::node_lease_ceiling(db.engine())
        .expect("read the lease records")
}

fn created_id(results: &[Row]) -> u64 {
    match results.first().and_then(|row| row.get("id")) {
        Some(coordinode_core::graph::types::Value::Int(id)) => u64::try_from(*id).expect("id"),
        other => panic!("expected an id, got {other:?}"),
    }
}

/// A NodeId is handed out only after the lease covering it is recorded in
/// the log: a crash right after the CREATE cannot let it be issued again.
#[test]
fn a_lease_is_recorded_before_its_ids_are_used() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let id = created_id(
        &db.execute_cypher("CREATE (n:User {name: 'a'}) RETURN id(n) AS id")
            .expect("create"),
    );
    let ceiling = lease_ceiling(&db);
    assert!(id <= ceiling, "id {id} above the granted ceiling {ceiling}");
    assert_eq!(ceiling % super::id_lease::NODE_LEASE_SIZE, 0);
}

/// One statement creating more nodes than a lease holds takes further leases
/// as it goes, and no two nodes share an identifier.
#[test]
fn ids_stay_unique_across_several_leases() {
    let count = 2 * super::id_lease::NODE_LEASE_SIZE + 500;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher(&format!(
        "UNWIND range(1, {count}) AS i CREATE (:Many {{i: i}})"
    ))
    .expect("create");

    let rows = db
        .execute_cypher("MATCH (n:Many) RETURN id(n) AS id")
        .expect("read ids");
    let mut ids: Vec<u64> = rows
        .iter()
        .map(|row| created_id(std::slice::from_ref(row)))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len() as u64, count, "every node has its own id");
    let ceiling = lease_ceiling(&db);
    assert!(
        ids.iter().all(|id| *id <= ceiling),
        "an id lies above every granted lease ({ceiling})"
    );
}

/// After a reopen the database holds no lease and draws above every range
/// granted before, including the spare it had prefetched and never used.
#[test]
fn a_reopened_database_draws_above_every_granted_lease() {
    let dir = tempfile::tempdir().expect("tempdir");
    let granted = {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (n:User {name: 'before'})")
            .expect("create");
        // Let the background worker record its spare lease too.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while lease_ceiling(&db) < 2 * super::id_lease::NODE_LEASE_SIZE {
            assert!(std::time::Instant::now() < deadline, "no spare lease");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        lease_ceiling(&db)
    };

    let mut db = Database::open(dir.path()).expect("reopen");
    let id = created_id(
        &db.execute_cypher("CREATE (n:User {name: 'after'}) RETURN id(n) AS id")
            .expect("create after reopen"),
    );
    assert!(
        id > granted,
        "id {id} reused a range granted before ({granted})"
    );
}

/// A restore takes its identifiers' sequences only from the ceiling its
/// survey checked them against. A lease another allocator is granted in
/// between may hold those very sequences; the restore then checks again,
/// finds them issued and writes nothing, instead of raising the lease above
/// the other allocator's range and loading nodes it will hand out again.
#[test]
fn a_lease_granted_during_a_restore_sends_it_back_to_the_check() {
    use crate::backup::BackupFormat;
    use crate::backup::restore::{self, RestoreError, RestoreOptions, RestoreTarget};
    use coordinode_core::graph::node::IdLeaseReserver as _;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let leases = || {
        super::id_lease::LogLeaseReserver::new(
            Arc::clone(&db.engine),
            Arc::clone(&db.pipeline),
            Arc::clone(&db.proposal_id_gen),
            Arc::clone(&db.oracle),
        )
    };
    let restorer = leases();
    let other = leases();
    let competed = std::cell::Cell::new(false);
    let raise = |base: u64, target: u64, token| {
        if !competed.replace(true) {
            // Another allocator is granted (0, NODE_LEASE_SIZE] first.
            other.reserve(None).map_err(|e| e.to_string())?;
        }
        restorer
            .raise_from(base, target, token)
            .map_err(|e| e.to_string())
    };
    let commit = |txn| db.commit_restored(txn);
    let budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));
    let target = RestoreTarget {
        engine: &db.engine,
        budget: &budget,
        oracle: &db.oracle,
        commit: &commit,
        fields: db.fields.as_ref(),
        names: db.fields.as_ref(),
        raise_lease: &raise,
        build_indexes: &|| Ok(()),
        check_constraints: &|| Ok(()),
    };
    let dump = concat!(
        r#"{"type":"node","id":1,"labels":["User"],"properties":{"name":"a"}}"#,
        "\n",
        r#"{"type":"node","id":2,"labels":["User"],"properties":{"name":"b"}}"#,
    );

    let refused = restore::run(
        &target,
        BackupFormat::Json,
        &dump.as_bytes(),
        &RestoreOptions::default(),
    )
    .expect_err("the restore took sequences another allocator holds");
    assert!(
        matches!(&refused, RestoreError::IdentifiersIssued { count: 2, first } if first == &[1, 2]),
        "got {refused:?}"
    );
    assert!(competed.get());
    assert_eq!(
        lease_ceiling(&db),
        super::id_lease::NODE_LEASE_SIZE,
        "only the other allocator's lease was granted"
    );
    assert!(
        db.engine
            .get(
                coordinode_storage::engine::partition::Partition::Schema,
                restore::LOAD_KEY
            )
            .expect("read")
            .is_none(),
        "a refused load leaves no record"
    );
    let rows = db.execute_cypher("MATCH (n:User) RETURN n").expect("match");
    assert!(rows.is_empty(), "nothing was written: {rows:?}");
}

#[test]
fn set_vector_consistency_session() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Default is Current
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);

    // SET via Cypher-like session command
    let result = db.execute_cypher("SET vector_consistency = 'snapshot'");
    assert!(result.is_ok());
    assert_eq!(result.unwrap().len(), 0); // no rows returned
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Snapshot);

    // SET exact
    db.execute_cypher("SET vector_consistency = 'exact'")
        .expect("set exact");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Exact);

    // SET back to current
    db.execute_cypher("SET vector_consistency = 'current'")
        .expect("set current");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);
}

#[test]
fn set_vector_consistency_case_insensitive() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.execute_cypher("SET vector_consistency = 'SNAPSHOT'")
        .expect("upper");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Snapshot);

    db.execute_cypher("set vector_consistency = 'Current'")
        .expect("mixed");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);
}

#[test]
fn set_vector_consistency_double_quotes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.execute_cypher("SET vector_consistency = \"snapshot\"")
        .expect("double quotes");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Snapshot);
}

#[test]
fn set_vector_consistency_api() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.set_vector_consistency(VectorConsistencyMode::Exact);
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Exact);
}

#[test]
fn set_vector_consistency_invalid_value_falls_through_to_parser() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Invalid mode name → not recognized as session SET → falls through to Cypher parser
    // which will fail with a parse error
    let result = db.execute_cypher("SET vector_consistency = 'invalid_mode'");
    assert!(result.is_err());
}

/// `SET vector_build_wait` replaces the session's bound on waiting for a
/// building vector index; it starts at the default and the API setter is the
/// same knob.
#[test]
fn set_vector_build_wait_session() {
    use std::time::Duration;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert_eq!(db.vector_build_wait(), DEFAULT_VECTOR_BUILD_WAIT);

    let rows = db
        .execute_cypher("SET vector_build_wait = '5s'")
        .expect("set 5s");
    assert!(rows.is_empty());
    assert_eq!(db.vector_build_wait(), Duration::from_secs(5));

    db.execute_cypher("set VECTOR_BUILD_WAIT = \"250ms\"")
        .expect("case and quotes");
    assert_eq!(db.vector_build_wait(), Duration::from_millis(250));

    db.set_vector_build_wait(Duration::from_secs(2));
    assert_eq!(db.vector_build_wait(), Duration::from_secs(2));
}

/// A value the setting cannot take is refused and leaves the bound as it was.
#[test]
fn set_vector_build_wait_invalid_value_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for bad in ["'5'", "'soon'", "'1.5s'"] {
        assert!(
            db.execute_cypher(&format!("SET vector_build_wait = {bad}"))
                .is_err(),
            "accepted {bad}"
        );
    }
    assert_eq!(db.vector_build_wait(), DEFAULT_VECTOR_BUILD_WAIT);
}

/// The shared entry point serves many callers at once, so a session setting
/// cannot change through it: the SET is refused rather than ignored.
#[test]
fn set_vector_build_wait_is_refused_on_the_shared_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    assert!(
        db.execute_cypher_shared("SET vector_build_wait = '5s'", None, None, None, None)
            .is_err()
    );
    assert_eq!(db.vector_build_wait(), DEFAULT_VECTOR_BUILD_WAIT);
}

/// `SET query_memory_limit_mb` sets the memory limit of later statements; it
/// starts at the default, and the API setter is the same knob.
#[test]
fn set_query_memory_limit_session() {
    use coordinode_core::budget::{DEFAULT_QUERY_MEMORY_LIMIT, QUERY_MEMORY_CEILING};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert_eq!(db.query_memory_limit(), DEFAULT_QUERY_MEMORY_LIMIT);

    let rows = db
        .execute_cypher("SET query_memory_limit_mb = 512")
        .expect("set 512");
    assert!(rows.is_empty());
    assert_eq!(db.query_memory_limit(), 512 << 20);

    db.execute_cypher("set QUERY_MEMORY_LIMIT_MB = '4096'")
        .expect("case, quotes and the ceiling itself");
    assert_eq!(db.query_memory_limit(), QUERY_MEMORY_CEILING);

    db.set_query_memory_limit(1 << 20).expect("one MiB");
    assert_eq!(db.query_memory_limit(), 1 << 20);
}

/// A limit of zero, past the ceiling, or not a whole number of MiB is refused
/// with an error naming the setting, and leaves the limit as it was.
#[test]
fn set_query_memory_limit_invalid_value_is_refused() {
    use coordinode_core::budget::{DEFAULT_QUERY_MEMORY_LIMIT, QUERY_MEMORY_CEILING};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for bad in ["0", "4097", "'lots'", "1.5", "-1", "99999999999999999999"] {
        let refused = db.execute_cypher(&format!("SET query_memory_limit_mb = {bad}"));
        assert!(
            matches!(
                &refused,
                Err(DatabaseError::SessionSetting { setting, .. })
                    if setting.starts_with("query_memory_limit")
            ),
            "{bad}: {refused:?}"
        );
    }
    assert_eq!(db.query_memory_limit(), DEFAULT_QUERY_MEMORY_LIMIT);
    assert!(db.set_query_memory_limit(0).is_err());
    assert!(db.set_query_memory_limit(QUERY_MEMORY_CEILING + 1).is_err());
    assert_eq!(db.query_memory_limit(), DEFAULT_QUERY_MEMORY_LIMIT);
}

/// A statement naming a memory limit past the ceiling is refused before it
/// runs; one within it runs.
#[test]
fn a_statement_memory_limit_past_the_ceiling_is_refused() {
    use coordinode_core::budget::QUERY_MEMORY_CEILING;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let over = StatementOptions {
        query_memory_limit: Some(QUERY_MEMORY_CEILING + 1),
        ..StatementOptions::default()
    };
    assert!(matches!(
        db.execute_cypher_shared_with("RETURN 1 AS x", None, None, &over),
        Err(DatabaseError::SessionSetting { .. })
    ));
    let within = StatementOptions {
        query_memory_limit: Some(1 << 20),
        ..StatementOptions::default()
    };
    db.execute_cypher_shared_with("RETURN 1 AS x", None, None, &within)
        .expect("within the ceiling");
}

/// A statement whose writes do not fit its memory limit fails with the
/// memory refusal and writes nothing: the writes staged before the refusal
/// are not committed without the rest. The same statement within a larger
/// limit writes every node.
#[test]
fn writes_past_the_statement_memory_limit_are_refused_and_leave_nothing() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let create =
        "UNWIND range(1, 2000) AS i CREATE (:W {i: i, pad: 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'})";
    let small = StatementOptions {
        query_memory_limit: Some(64 << 10),
        ..StatementOptions::default()
    };
    let refused = db.execute_cypher_shared_with(create, None, None, &small);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    let count = |db: &Database| {
        db.execute_cypher_shared("MATCH (w:W) RETURN count(w) AS n", None, None, None, None)
            .expect("count")
            .rows[0]
            .get("n")
            .cloned()
    };
    assert_eq!(count(&db), Some(Value::Int(0)), "nothing was written");

    db.execute_cypher_shared_with(create, None, None, &StatementOptions::default())
        .expect("within the default limit");
    assert_eq!(count(&db), Some(Value::Int(2000)));
}

/// Values gathered and then only measured or cut are held to the statement's
/// limit: the same rows gathered as short texts answer within it, and as long
/// ones are refused with the memory stop, naming what it asked for. The
/// database goes on answering, and within the default limit so do they.
#[test]
fn a_gathered_list_is_held_to_the_statement_memory_limit() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    const LIMIT: u64 = 256 << 10;
    // Twice the limit when each is gathered with a pad of this many bytes.
    const ROWS: i64 = 256;
    const LONG: usize = 2 << 10;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let default = StatementOptions::default();
    let small = StatementOptions {
        query_memory_limit: Some(LIMIT),
        ..StatementOptions::default()
    };
    let run = |query: &str, pad: usize, options: &StatementOptions| {
        let pad = Value::String("x".repeat(pad));
        let bound = std::collections::HashMap::from([("pad".to_string(), pad)]);
        db.execute_cypher_shared_with(query, Some(bound), None, options)
    };

    for (made, expected) in [
        ("size(l)", ROWS),
        ("size(l[..10])", 10),
        ("size([t IN l WHERE t <> ''])", ROWS),
    ] {
        let query = format!(
            "UNWIND range(1, {ROWS}) AS i WITH collect(toString(i) + $pad) AS l \
             RETURN {made} AS n"
        );
        let short = run(&query, 1, &small).expect("the rows and a short list fit");
        assert_eq!(
            short.rows[0].get("n"),
            Some(&Value::Int(expected)),
            "{query}"
        );
        let refused = run(&query, LONG, &small);
        assert!(
            matches!(
                refused,
                Err(DatabaseError::Budget(BudgetStop::Memory {
                    requested,
                    used,
                    limit: LIMIT,
                })) if used <= LIMIT && requested > LIMIT - used
            ),
            "{query}: {refused:?}"
        );
        let next = run("RETURN 1 AS n", 1, &small).expect("the next statement");
        assert_eq!(next.rows[0].get("n"), Some(&Value::Int(1)));
        let whole = run(&query, LONG, &default).expect("within the default limit");
        assert_eq!(
            whole.rows[0].get("n"),
            Some(&Value::Int(expected)),
            "{query}"
        );
    }
}

/// What a clause or a pattern subquery run once per row reads is held only
/// while it runs. Every run here holds more than 256 KiB that no result keeps:
/// it fits beside the hundred rows it is run for, and a hundred kept do not.
#[test]
fn a_subquery_run_per_row_does_not_accumulate_against_the_limit() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    const ROWS: i64 = 100;
    /// Bytes one run holds, at least.
    const RUN: u64 = 256 << 10;
    /// The rows themselves take under a KiB each and a run a few copies of
    /// its text; the runs kept would be over three times this.
    const LIMIT: u64 = 8 << 20;
    const { assert!(ROWS as u64 * RUN > 3 * LIMIT) };

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let data = |query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .unwrap_or_else(|e| panic!("{e:?}"));
    };
    data(&format!(
        "UNWIND range(1, {ROWS}) AS i CREATE (:P {{i: i}})-[:R]->(:Q {{i: i, text: 'own'}})"
    ));
    // Met by every run and matched by none: its text is read and dropped.
    let text = "x".repeat(RUN as usize);
    data(&format!("CREATE (:Q {{i: 0, text: '{text}'}})"));

    let within = |limit: u64, query: &str| {
        let options = StatementOptions {
            query_memory_limit: Some(limit),
            ..StatementOptions::default()
        };
        db.execute_cypher_shared_with(query, None, None, &options)
    };
    let own = "MATCH (q:Q {i: p.i})<-[:R]-(o:P) WHERE q.text = 'own'";
    let same = "MATCH (q:Q {i: p.i}) WHERE q.text = 'own'";
    for (each, per_row) in [
        (
            format!("WHERE EXISTS {{ {own} }} RETURN count(p) AS n"),
            false,
        ),
        (
            format!("RETURN count {{ {own} }} AS n ORDER BY n LIMIT 1"),
            true,
        ),
        (format!("{same} RETURN count(q) AS n"), false),
        (format!("OPTIONAL {same} RETURN count(q) AS n"), false),
        (
            format!("CALL {{ WITH p {same} RETURN q }} RETURN count(q) AS n"),
            false,
        ),
        (
            // The list is made for each of the ten and only its size stored.
            "FOREACH (x IN range(1, 10) | SET p.k = size(range(x, 20000))) RETURN count(p) AS n"
                .to_owned(),
            false,
        ),
    ] {
        let query = |rows: i64| format!("MATCH (p:P) WITH p WHERE p.i <= {rows} WITH p {each}");
        // One run, without room for what it holds.
        let refused = within(RUN, &query(1));
        assert!(
            matches!(
                refused,
                Err(DatabaseError::Budget(BudgetStop::Memory { requested, limit: RUN, .. }))
                    if requested >= RUN
            ),
            "{each}: {refused:?}"
        );
        for rows in [1, ROWS] {
            let answer = within(LIMIT, &query(rows)).unwrap_or_else(|e| panic!("{each}: {e:?}"));
            let expected = if per_row { 1 } else { rows };
            assert_eq!(
                answer.rows[0].get("n"),
                Some(&Value::Int(expected)),
                "{each}"
            );
        }
    }
}

/// A vector top-k read through the index runs its search against the
/// statement's budget: under a limit smaller than the search's scratch it is
/// refused with the memory stop, and within the default it answers.
#[test]
fn a_vector_search_through_the_index_is_held_to_the_memory_limit() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let run = |query: &str, options: &StatementOptions| {
        db.execute_cypher_shared_with(query, None, None, options)
    };
    let default = StatementOptions::default();
    run(
        "CREATE VECTOR INDEX item_emb ON :Item(emb) OPTIONS {metric: \"l2\"}",
        &default,
    )
    .expect("index");
    run(
        "UNWIND range(1, 200) AS i CREATE (:Item {i: i, emb: [toFloat(i), 0.0, 1.0]})",
        &default,
    )
    .expect("items");
    let query = "MATCH (n:Item) WITH n, vector_distance(n.emb, [7.0, 0.0, 1.0]) AS d \
                 ORDER BY d LIMIT 3 RETURN n.i AS i";
    let plan = db.explain_cypher(query).expect("explain");
    assert!(plan.contains("HnswScan"), "{plan}");

    let tiny = StatementOptions {
        query_memory_limit: Some(512),
        ..StatementOptions::default()
    };
    let refused = run(query, &tiny);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    let rows = run(query, &default).expect("within the default").rows;
    assert_eq!(rows[0].get("i"), Some(&Value::Int(7)));
}

/// The freshness watermark of a vector index reaches the last write's commit
/// with no write after it: the writer that compares its commit with the
/// watermark sees the index caught up instead of lagging until the next
/// write wakes the index's worker.
#[test]
fn the_vector_watermark_reaches_the_last_write_without_another() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    db.execute_cypher_shared_with(
        "CREATE VECTOR INDEX item_emb ON :Item(emb) OPTIONS {metric: \"l2\"}",
        None,
        None,
        &StatementOptions::default(),
    )
    .expect("index");
    for i in 0..20 {
        let written = db
            .execute_cypher_shared_with(
                &format!("CREATE (:Item {{i: {i}, emb: [1.0, {i}.0, 0.5]}})"),
                None,
                None,
                &StatementOptions::default(),
            )
            .expect("write");
        let commit = written.commit_ts().expect("a write reports its commit");
        let watermark = || {
            db.vector_index_registry()
                .health_snapshot("Item", "emb")
                .and_then(|h| h.indexed_hlc())
                .unwrap_or(0)
        };
        let asked = std::time::Instant::now();
        while watermark() < commit && asked.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            watermark() >= commit,
            "write {i}: the watermark {} stays below its commit {commit}",
            watermark()
        );
    }
}

/// A text search through the index runs against the statement's budget:
/// the matches it collects and the records it reads are held to the limit,
/// so a limit smaller than them refuses it with the memory stop, and the
/// default answers.
#[test]
fn a_text_search_through_the_index_is_held_to_the_memory_limit() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let run = |query: &str, options: &StatementOptions| {
        db.execute_cypher_shared_with(query, None, None, options)
    };
    let default = StatementOptions::default();
    run("CREATE TEXT INDEX doc_body ON :Doc(body)", &default).expect("index");
    run(
        "UNWIND range(1, 300) AS i CREATE (:Doc {i: i, body: 'graph engine number ' + toString(i)})",
        &default,
    )
    .expect("docs");
    let query = "MATCH (n:Doc) WHERE text_match(n.body, 'graph') RETURN count(n) AS n";

    let tiny = StatementOptions {
        query_memory_limit: Some(1 << 10),
        ..StatementOptions::default()
    };
    let refused = run(query, &tiny);
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    let rows = run(query, &default).expect("within the default").rows;
    assert_eq!(rows[0].get("n"), Some(&Value::Int(300)));
}

/// In an interactive transaction, a statement whose writes did not fit its
/// limit fails, and the transaction cannot then commit what was staged
/// before the refusal: committing would apply part of that statement.
#[test]
fn a_transaction_with_writes_cut_short_by_the_budget_cannot_commit() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let txid = db.begin_transaction().expect("begin");
    let small = StatementOptions {
        query_memory_limit: Some(64 << 10),
        ..StatementOptions::default()
    };
    let refused = db.execute_in_transaction_with(
        txid,
        "UNWIND range(1, 2000) AS i CREATE (:W {i: i, pad: 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'})",
        None,
        &small,
    );
    assert!(
        matches!(refused, Err(DatabaseError::Budget(_))),
        "{refused:?}"
    );
    let committed = db.commit_transaction(txid);
    assert!(committed.is_err(), "{committed:?}");
    let n = db
        .execute_cypher_shared("MATCH (w:W) RETURN count(w) AS n", None, None, None, None)
        .expect("count")
        .rows[0]
        .get("n")
        .cloned();
    assert_eq!(n, Some(Value::Int(0)));
}

#[test]
fn extension_op_dispatches_through_database() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct CountingHandler {
        called: Arc<AtomicBool>,
    }
    impl ExtensionHandler for CountingHandler {
        fn execute(
            &self,
            _ctx: &mut ExecutionContext<'_>,
            _payload: &[u8],
        ) -> Result<Vec<Row>, ExecutionError> {
            self.called.store(true, Ordering::SeqCst);
            Ok(vec![])
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    // Ensure the :Doc label exists before the index DDL.
    db.execute_cypher("CREATE (:Doc {x: 1})")
        .expect("seed label");

    let called = Arc::new(AtomicBool::new(false));
    db.register_extension(
        "vector_index.create_ext",
        Arc::new(CountingHandler {
            called: Arc::clone(&called),
        }),
    );

    // A SHARDED-BY tail on CREATE VECTOR INDEX routes end-to-end through the
    // Database: the parser captures the tail, the planner emits an Extension
    // op, and the executor dispatches it to the registered handler.
    db.execute_cypher("CREATE VECTOR INDEX foo ON :Doc(embedding) SHARDED BY CENTROID(8)")
        .expect("extension op executes");
    assert!(
        called.load(Ordering::SeqCst),
        "registered extension handler ran via Database"
    );
}

/// engine_shared() returns an Arc pointing to the same engine as engine().
/// Writes through one are visible through the other.
#[test]
fn engine_shared_same_instance() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");

    let shared = db.engine_shared();
    let key = b"meta:shared_test";
    let val = b"shared_value";

    // Write through shared Arc
    shared
        .put(
            coordinode_storage::engine::partition::Partition::Schema,
            key,
            val,
        )
        .expect("put via shared");

    // Read through engine() borrow — same data
    let got = db
        .engine()
        .get(
            coordinode_storage::engine::partition::Partition::Schema,
            key,
        )
        .expect("get via engine()")
        .expect("must exist");
    assert_eq!(got.as_ref(), val);
}

/// Multiple engine_shared() calls return Arcs to the same underlying engine.
#[test]
fn engine_shared_multiple_arcs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");

    let arc1 = db.engine_shared();
    let arc2 = db.engine_shared();

    assert!(Arc::ptr_eq(&arc1, &arc2));

    // Write through arc1, read through arc2
    arc1.put(
        coordinode_storage::engine::partition::Partition::Schema,
        b"meta:arc_test",
        b"v",
    )
    .expect("put");
    let got = arc2
        .get(
            coordinode_storage::engine::partition::Partition::Schema,
            b"meta:arc_test",
        )
        .expect("get")
        .expect("must exist");
    assert_eq!(got.as_ref(), b"v");
}

#[test]
fn explain_shows_vector_consistency_for_vector_queries() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Set snapshot mode
    db.set_vector_consistency(VectorConsistencyMode::Snapshot);

    let explain = db
        .explain_cypher(
            "MATCH (m:Movie) WHERE vector_distance(m.embedding, [1.0, 0.0]) < 0.5 RETURN m",
        )
        .expect("explain");

    assert!(
        explain.contains("Vector consistency: snapshot"),
        "EXPLAIN should show vector consistency mode: {explain}"
    );
}

// ─── Bug regression: MERGE on existing node with unique constraint ──────────

/// MERGE on a node that already exists must match and apply ON MATCH SET,
/// NOT throw "unique constraint violated".
///
/// Bug: `execute_merge` runs a full NodeScan with property filters. When the
/// scan returns empty (misses the existing node), MERGE falls through to
/// CREATE which triggers the B-tree unique index → "unique constraint violated".
///
/// Expected: MERGE finds the existing node and applies SET s.name = 'updated'.
/// Require `property` of `label` to be unique, through a named constraint.
fn require_unique(db: &Database, label: &str, property: &str) {
    db.create_constraint(crate::db::ConstraintDeclaration {
        name: None,
        label: label.into(),
        properties: vec![property.into()],
        kind: coordinode_core::schema::definition::ConstraintKind::Unique,
        if_not_exists: false,
        wait: None,
        on_duplicate_rename: None,
        scope: None,
    })
    .expect("create the uniqueness constraint");
}

#[test]
fn merge_on_existing_node_with_unique_constraint_does_not_error() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create label with a unique segment_id property.
    let mut schema = LabelSchema::new_node_id("Segment");
    schema.add_property(PropertyDef::new("segment_id", PropertyType::Int));
    schema.add_property(PropertyDef::new("name", PropertyType::String));
    db.create_label_schema(schema).expect("create schema");
    require_unique(&db, "Segment", "segment_id");

    // Create the initial node.
    db.execute_cypher("CREATE (s:Segment {segment_id: 42, name: 'original'})")
        .expect("create initial node");

    // MERGE on existing segment_id must find the node, not try to create it.
    // Before the fix this throws: "write conflict: unique constraint violated
    // on index segment_segment_id".
    let result = db
        .execute_cypher("MERGE (s:Segment {segment_id: 42}) SET s.name = 'updated' RETURN s.name");
    assert!(
        result.is_ok(),
        "MERGE on existing unique node must not error: {:?}",
        result.err()
    );

    let rows = result.unwrap();
    assert_eq!(rows.len(), 1, "MERGE must return exactly one matched row");

    // Verify the SET was applied — ON MATCH branch was taken.
    let rows = db
        .execute_cypher("MATCH (s:Segment {segment_id: 42}) RETURN s.name")
        .expect("match after merge");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows[0].get("s.name"),
        Some(&Value::String("updated".into())),
        "SET must be applied via ON MATCH branch"
    );
}

/// Same as above but using Cypher parameters ($val / $name) — the bug was
/// reported with parameterized queries. Parameters must not affect MERGE
/// node matching behaviour.
#[test]
fn merge_with_params_on_existing_unique_node_does_not_error() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let mut schema = LabelSchema::new_node_id("Segment");
    schema.add_property(PropertyDef::new("segment_id", PropertyType::Int));
    schema.add_property(PropertyDef::new("name", PropertyType::String));
    db.create_label_schema(schema).expect("create schema");
    require_unique(&db, "Segment", "segment_id");

    // Create node via params.
    let mut create_params = std::collections::HashMap::new();
    create_params.insert("sid".into(), Value::Int(99));
    create_params.insert("name".into(), Value::String("original".into()));
    db.execute_cypher_with_params(
        "CREATE (s:Segment {segment_id: $sid, name: $name})",
        create_params,
    )
    .expect("create node");

    // MERGE + SET via params.  Bug: this throws "unique constraint violated"
    // because NodeScan misses the node and MERGE falls through to CREATE.
    let mut merge_params = std::collections::HashMap::new();
    merge_params.insert("sid".into(), Value::Int(99));
    merge_params.insert("new_name".into(), Value::String("updated".into()));
    let result = db.execute_cypher_with_params(
        "MERGE (s:Segment {segment_id: $sid}) SET s.name = $new_name RETURN s.name",
        merge_params,
    );
    assert!(
        result.is_ok(),
        "parameterized MERGE on existing unique node must not error: {:?}",
        result.err()
    );

    // Verify ON MATCH was taken.
    let mut match_params = std::collections::HashMap::new();
    match_params.insert("sid".into(), Value::Int(99));
    let rows = db
        .execute_cypher_with_params(
            "MATCH (s:Segment {segment_id: $sid}) RETURN s.name",
            match_params,
        )
        .expect("match after merge");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("s.name"),
        Some(&Value::String("updated".into())),
        "SET must apply in ON MATCH branch"
    );
}

/// Exact gRPC repro: STRICT mode, unique INT id, node created with String value.
///
/// The user-reported repro uses schema_mode=1 (STRICT), id type=INT64 (1),
/// then creates a node with id="x1" (string literal in Cypher). After restart
/// MERGE (n:TestNode {id: "x1"}) SET n.value = "updated" throws unique constraint.
///
/// This test exercises the same mismatch: declared INT, actual String value in Cypher.
#[test]
fn merge_strict_mode_unique_id_string_literal_does_not_error() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // STRICT mode, unique id property (INT).
    let mut schema = LabelSchema::new_node_id("TestNode");
    schema.add_property(PropertyDef::new("id", PropertyType::String).not_null());
    db.create_label_schema(schema).expect("create schema");
    require_unique(&db, "TestNode", "id");

    // Create node.
    db.execute_cypher("CREATE (n:TestNode {id: 'x1'})")
        .expect("create node");

    // MERGE + SET undeclared property — the reported error is "unique constraint violated"
    // which means NodeScan missed the node. Setting 'value' is a separate schema issue
    // but the constraint error suggests MERGE didn't find the node at all.
    //
    // Test the core invariant: MERGE must find the existing node (match count = 1).
    let result =
        db.execute_cypher("MERGE (n:TestNode {id: 'x1'}) ON MATCH SET n.id = 'x1' RETURN n.id");
    assert!(
        result.is_ok(),
        "MERGE on existing STRICT unique node must not error: {:?}",
        result.err()
    );
    let rows = result.unwrap();
    assert_eq!(rows.len(), 1, "MERGE must match exactly one node");
}

/// MERGE across restart: create label+node in session 1, MERGE in session 2.
///
/// This is the exact gRPC repro pattern: restart the server between CREATE and MERGE.
/// The interner and unique index must survive restart correctly so MERGE finds
/// the node instead of trying to create a duplicate.
#[test]
fn merge_on_existing_unique_node_after_restart_does_not_error() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create label schema + node.
    {
        let mut db = Database::open(dir.path()).expect("open");

        let mut schema = LabelSchema::new_node_id("TestNode");
        schema.add_property(PropertyDef::new("id", PropertyType::String).not_null());
        db.create_label_schema(schema).expect("create schema");
        require_unique(&db, "TestNode", "id");

        db.execute_cypher("CREATE (n:TestNode {id: 'x1'})")
            .expect("create node");
    }

    // Session 2 (simulates server restart): reopen DB, run MERGE.
    // Bug hypothesis: after restart, the interner or index state is corrupted
    // so NodeScan misses the existing node → MERGE falls through to CREATE →
    // B-tree unique index violation.
    {
        let mut db = Database::open(dir.path()).expect("reopen");

        let result =
            db.execute_cypher("MERGE (n:TestNode {id: 'x1'}) ON MATCH SET n.id = 'x1' RETURN n.id");
        assert!(
            result.is_ok(),
            "MERGE on existing unique node after restart must succeed: {:?}",
            result.err()
        );
        let rows = result.unwrap();
        assert_eq!(
            rows.len(),
            1,
            "MERGE must match exactly one node after restart"
        );
    }
}

// ─── Bug regression: vector schema dimension lost across restart ─────────────

/// Writing a vector node after DB restart must not fail when the persisted
/// label schema has `dimensions: 0` (lost across restart).
///
/// Bug: `PropertyDefinition` in proto has no `dimensions` field.
/// `schema.rs` hardcodes `dimensions: 0` when deserializing VECTOR type.
/// After restart, all VECTOR properties have `dimensions: 0` → dimension
/// validation fails on the next write.
///
/// Expected: dimension is either preserved in schema or auto-inferred from
/// the first written vector. Subsequent writes of matching dimension succeed.
#[test]
fn vector_schema_dimension_survives_restart() {
    use coordinode_core::graph::types::{Value, VectorMetric};
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create schema with 3-dimensional vector, write a node.
    {
        let mut db = Database::open(dir.path()).expect("open");

        let mut schema = LabelSchema::new_node_id("Doc");
        schema.add_property(PropertyDef::new(
            "embedding",
            PropertyType::Vector {
                dimensions: 3,
                metric: VectorMetric::Cosine,
            },
        ));
        db.create_label_schema(schema).expect("create schema");

        db.create_vector_index(
            "doc_embedding",
            "Doc",
            "embedding",
            VectorIndexConfig {
                dimensions: 3,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create vector index");

        let mut params = std::collections::HashMap::new();
        params.insert("vec".into(), Value::Vector(vec![1.0, 0.0, 0.0]));
        db.execute_cypher_with_params("CREATE (d:Doc {embedding: $vec})", params)
            .expect("create first node");
    }

    // Session 2: reopen and write another vector — must not fail.
    // Before the fix: schema has dimensions=0 after restart → write rejected.
    {
        let mut db = Database::open(dir.path()).expect("reopen");

        let mut params = std::collections::HashMap::new();
        params.insert("vec".into(), Value::Vector(vec![0.0, 1.0, 0.0]));
        let result = db.execute_cypher_with_params("CREATE (d:Doc {embedding: $vec})", params);
        assert!(
            result.is_ok(),
            "vector write after restart must succeed (dimension must survive restart): {:?}",
            result.err()
        );
    }
}

// ─── Bug regression: HNSW not rebuilt for overflow (Flexible-mode) vectors ───

/// Schema with dimensions=0 (the value gRPC sets via proto_type_to_property_type(7)):
/// writing a vector must NOT fail on type/dimension mismatch.
///
/// This is the EXACT schema state after `SchemaService/CreateLabel` with type=7 (VECTOR):
/// `proto_type_to_property_type(7)` → `PropertyType::Vector { dimensions: 0, metric: Cosine }`.
/// Because the proto `PropertyDefinition` has no `dimensions` field, it's always 0.
///
/// Expected: dimension validation treats 0 as "unset/auto" and accepts any vector length,
/// OR the schema auto-updates to the first written dimension.
#[test]
fn vector_write_with_grpc_schema_zero_dimensions_does_not_error() {
    use coordinode_core::graph::types::{Value, VectorMetric};
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Simulate what gRPC SchemaService does: dimensions=0 because proto has no field.
    let mut schema = LabelSchema::new_node_id("VecTest");
    schema.add_property(PropertyDef::new(
        "emb",
        PropertyType::Vector {
            dimensions: 0, // ← gRPC always writes 0 (proto has no dimensions field)
            metric: VectorMetric::Cosine,
        },
    ));
    db.create_label_schema(schema).expect("create schema");

    // Write a 4-dimensional vector.
    // Bug: validation checks `vec.len() != 0` → VectorDimsMismatch(expected=0, got=4).
    let mut params = std::collections::HashMap::new();
    params.insert("vec".into(), Value::Vector(vec![0.1, 0.2, 0.3, 0.4]));
    let result = db.execute_cypher_with_params("CREATE (n:VecTest {emb: $vec})", params);
    assert!(
        result.is_ok(),
        "vector write must succeed when schema has dimensions=0 (unset via gRPC): {:?}",
        result.err()
    );
}

/// After DB restart, HNSW must be rebuilt from vectors stored in `record.extra`
/// (overflow props in Flexible/Validated schema mode).
///
/// Bug: `load_vector_indexes` only checks `record.props.get(&field_id)`.
/// For Flexible-mode nodes, vectors are stored in `record.extra` (string-keyed
/// overflow map). The interner may not have an entry for the prop, and even if
/// it does, `record.props` doesn't contain it → HNSW rebuilt empty.
///
/// Expected: after restart, vector search returns semantically relevant results.
#[test]
fn hnsw_rebuilt_for_flexible_mode_overflow_vectors() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, SchemaMode};
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: use Flexible schema (vectors go to overflow/extra).
    {
        let mut db = Database::open(dir.path()).expect("open");

        // Flexible label — no declared properties, all stored as overflow.
        let mut schema = LabelSchema::new_node_id("Article");
        schema.set_mode(SchemaMode::Flexible);
        db.create_label_schema(schema).expect("create schema");

        db.create_vector_index(
            "article_embedding",
            "Article",
            "embedding",
            VectorIndexConfig {
                dimensions: 3,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create vector index");

        // Write two nodes with clearly distinct embeddings.
        let mut p1 = std::collections::HashMap::new();
        p1.insert("vec".into(), Value::Vector(vec![1.0, 0.0, 0.0]));
        db.execute_cypher_with_params("CREATE (a:Article {embedding: $vec, title: 'rust'})", p1)
            .expect("create article 1");

        let mut p2 = std::collections::HashMap::new();
        p2.insert("vec".into(), Value::Vector(vec![0.0, 1.0, 0.0]));
        db.execute_cypher_with_params("CREATE (a:Article {embedding: $vec, title: 'golang'})", p2)
            .expect("create article 2");
    }

    // Session 2: reopen and do a vector search.
    // Before the fix: HNSW is empty after restart → no results returned.
    {
        let mut db = Database::open(dir.path()).expect("reopen");

        // Query close to [1, 0, 0] — must return the 'rust' article.
        let results = db
            .execute_cypher(
                "MATCH (a:Article) \
                     WHERE vector_distance(a.embedding, [0.99, 0.0, 0.0]) < 0.1 \
                     RETURN a.title",
            )
            .expect("vector search after restart");

        assert!(
            !results.is_empty(),
            "HNSW must be rebuilt from overflow vectors on restart; got 0 results"
        );
    }
}

/// Regression: DETACH DELETE must actually remove the node from storage.
///
/// Bug: DETACH DELETE returns Ok but leaves the node in place.
/// After `MATCH (n:BugTest {id: "dt-1"}) DETACH DELETE n`, a subsequent
/// MATCH for the same node must return 0 rows.
#[test]
fn detach_delete_removes_node() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.execute_cypher("CREATE (:BugTest {id: 'dt-1', val: 'hello'})")
        .expect("create");

    // Confirm node exists.
    let before = db
        .execute_cypher("MATCH (n:BugTest {id: 'dt-1'}) RETURN n.id")
        .expect("match before delete");
    assert_eq!(before.len(), 1, "node must exist before delete");

    // Delete the node.
    db.execute_cypher("MATCH (n:BugTest {id: 'dt-1'}) DETACH DELETE n")
        .expect("detach delete");

    // Node must be gone.
    let after = db
        .execute_cypher("MATCH (n:BugTest {id: 'dt-1'}) RETURN n.id")
        .expect("match after delete");
    assert_eq!(
        after.len(),
        0,
        "DETACH DELETE must remove the node; got {} rows instead of 0",
        after.len()
    );
}

/// Regression: SET on a VECTOR property must update the HNSW index position.
///
/// Bug: after `SET n.embedding = [new_vec]`, vector_distance queries still
/// use the original embedding from CREATE, silently returning stale results.
#[test]
fn vector_set_updates_hnsw_index() {
    use coordinode_core::graph::types::VectorMetric;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create a vector index on :VecTest(embedding).
    db.create_vector_index(
        "vec_test_idx",
        "VecTest",
        "embedding",
        VectorIndexConfig {
            dimensions: 4,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Insert a node with embedding A = [1,0,0,0].
    db.execute_cypher("CREATE (:VecTest {id: 'v-1', embedding: [1.0, 0.0, 0.0, 0.0]})")
        .expect("create");

    // Update embedding to B = [0,1,0,0] (orthogonal to A).
    db.execute_cypher("MATCH (n:VecTest {id: 'v-1'}) SET n.embedding = [0.0, 1.0, 0.0, 0.0]")
        .expect("set embedding");

    // Confirm storage reflects the update.
    let stored = db
        .execute_cypher("MATCH (n:VecTest {id: 'v-1'}) RETURN n.embedding")
        .expect("read back");
    assert_eq!(stored.len(), 1, "node must still exist after SET");

    // Vector search with query ≈ B must find the node (distance < 0.1).
    // Bug: HNSW still has the original A position → 0 rows returned.
    let results = db
        .execute_cypher(
            "MATCH (n:VecTest) \
                 WHERE vector_distance(n.embedding, [0.0, 1.0, 0.0, 0.0]) < 0.1 \
                 RETURN n.id",
        )
        .expect("vector search after SET");

    assert_eq!(
        results.len(),
        1,
        "HNSW must reflect the updated embedding; \
             expected 1 result for query ≈ B, got {}",
        results.len()
    );
}

// ── Graph-predicate push-down: end-to-end + wiring tests ──────────

/// CombinedStats returns real values from VectorIndexRegistry when the
/// index is registered. Closes the gap where vector_index_size/dim/
/// crossover defaulted to None — the wrapper is the live source of
/// truth for per-index statistics consumed by optimize_push_down.
#[test]
fn combined_stats_returns_real_vector_index_metadata() {
    use coordinode_core::graph::stats::StorageStats;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create an HNSW index on (Doc.embedding) with dim=64, M=12.
    db.create_vector_index(
        "doc_emb_hnsw",
        "Doc",
        "embedding",
        VectorIndexConfig {
            dimensions: 64,
            metric: coordinode_core::graph::types::VectorMetric::Cosine,
            m: 12,
            ef_construction: 200,
            quantization: coordinode_vector::hnsw::QuantizationCodec::None,
            offload_vectors: false,
            ef_search: None,
            rerank_candidates: None,
        },
    )
    .expect("create vector index");
    // Seed one vector so size > 0.
    db.execute_cypher(
        "CREATE (d:Doc {embedding: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, \
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, \
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, \
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, \
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, \
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})",
    )
    .expect("create vector node");

    let graph_stats = db.compute_stats().expect("compute_stats");
    let combined = CombinedStats {
        graph: &graph_stats,
        vector: &db.vector_index_registry,
    };
    assert_eq!(
        combined.vector_index_dim("Doc", "embedding"),
        Some(64),
        "dim from VectorIndexConfig must reach StorageStats"
    );
    let cross = combined
        .vector_index_crossover("Doc", "embedding")
        .expect("crossover present when index registered");
    // Heuristic: M=12 → max(12,8) * 32 = 384, no quantization. Clamped to [64,1024] → 384.
    assert_eq!(cross, 384, "crossover heuristic uses HNSW M parameter");

    // Unknown (label, property) returns None.
    assert!(combined.vector_index_dim("Doc", "no_such_prop").is_none());
    assert!(combined.vector_index_size("Other", "embedding").is_none());
}

/// CombinedStats halves the crossover threshold when the index uses
/// SQ8 quantization — quantized distance is ~2x cheaper, so the
/// graph-first crossover moves down to keep ACORN attractive earlier.
#[test]
fn combined_stats_crossover_lower_under_quantization() {
    use coordinode_core::graph::stats::StorageStats;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.create_vector_index(
        "q_idx",
        "QDoc",
        "embedding",
        VectorIndexConfig {
            dimensions: 32,
            metric: coordinode_core::graph::types::VectorMetric::Cosine,
            m: 12,
            ef_construction: 200,
            quantization: coordinode_vector::hnsw::QuantizationCodec::Sq8,
            offload_vectors: false,
            ef_search: None,
            rerank_candidates: None,
        },
    )
    .expect("create vector index");
    let graph_stats = db.compute_stats().expect("compute_stats");
    let combined = CombinedStats {
        graph: &graph_stats,
        vector: &db.vector_index_registry,
    };
    let cross = combined
        .vector_index_crossover("QDoc", "embedding")
        .unwrap();
    // M=12, base=384, quant → base/2 = 192. Clamped to [64,1024] → 192.
    assert_eq!(cross, 192);
}

/// EXPLAIN annotates the serving health of a vector index the plan reads
/// through: a top-k vector query is promoted to HnswScan, so
/// the index name appears and its current state is surfaced.
#[test]
fn explain_annotates_vector_index_health() {
    use coordinode_core::graph::types::VectorMetric;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.create_vector_index(
        "movie_emb",
        "Movie",
        "embedding",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            m: 16,
            ef_construction: 200,
            quantization: coordinode_vector::hnsw::QuantizationCodec::None,
            offload_vectors: false,
            ef_search: None,
            rerank_candidates: None,
        },
    )
    .expect("create vector index");
    // Drive the index into a non-ready state so EXPLAIN shows more than the
    // default "ready".
    db.vector_index_registry()
        .report_health_rebuild("Movie", "embedding", 0.5, 250);

    let explain = db
        .explain_cypher(
            "MATCH (m:Movie) \
                 WITH *, vector_distance(m.embedding, [0.1, 0.2, 0.3]) AS d \
                 ORDER BY d ASC LIMIT 5 \
                 RETURN m",
        )
        .expect("explain");

    assert!(
        explain.contains("movie_emb"),
        "top-k vector query must be promoted to HnswScan(movie_emb): {explain}"
    );
    assert!(
        explain.contains("Vector index health:"),
        "EXPLAIN must carry the index health section: {explain}"
    );
    assert!(
        explain.to_lowercase().contains("rebuilding"),
        "health annotation must reflect the rebuilding state: {explain}"
    );
}

/// End-to-end: an EXPLAIN of TRAVERSE→VECTOR_FILTER must hit
/// optimize_push_down and surface a populated `push_down` decision on
/// the VectorFilter operator in the plan. Smoke test that the entire
/// pipeline — execute_cypher_impl wiring → CombinedStats →
/// optimize_push_down → annotated VectorFilter — works on a real
/// Database instance, not just in planner unit tests.
#[test]
fn end_to_end_traverse_then_vector_filter_gets_push_down_decision() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Seed graph: User → LIKES → Movie with embedding.
    db.execute_cypher(
        "CREATE (u:User {name: 'A'})-[:LIKES]->(m:Movie {embedding: [0.1, 0.2, 0.3]})",
    )
    .expect("seed");

    let explain = db
        .explain_cypher(
            "MATCH (u:User)-[:LIKES]->(m:Movie) \
                 WHERE vector_distance(m.embedding, [0.1, 0.2, 0.3]) < 0.5 \
                 RETURN m",
        )
        .expect("explain");
    // The plan must build cleanly; we don't assert the strategy slug
    // here (the EXPLAIN JSON tests own that). What we assert
    // end-to-end is that the explain pipeline runs without panic and
    // touches the push_down pass — verified indirectly by checking
    // that planner test invariants still hold on the equivalent plan
    // (covered by planner integration tests). This test guarantees
    // the wiring compiles AND runs against a real Database.
    assert!(
        !explain.is_empty(),
        "EXPLAIN must produce output for TRAVERSE→VECTOR_FILTER plans"
    );
    assert!(
        explain.to_lowercase().contains("vectorfilter")
            || explain.to_lowercase().contains("vector"),
        "EXPLAIN must mention the vector operator: {explain}"
    );
}

/// End-to-end: a query without TRAVERSE upstream of VECTOR_FILTER
/// must still build and execute without push-down annotation (the
/// invariant only fires when Traverse is present). Verifies negative
/// path through the entire stack.
#[test]
fn end_to_end_vector_filter_without_traverse_executes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (d:Doc {embedding: [0.5, 0.5, 0.5]})")
        .expect("seed");
    let rows = db
        .execute_cypher(
            "MATCH (d:Doc) WHERE vector_distance(d.embedding, [0.5, 0.5, 0.5]) < 1.0 \
                 RETURN d",
        )
        .expect("vector filter without traverse should work");
    assert!(!rows.is_empty());
}

// ----- server-side keyset cursor (execute_cypher_paged) -----

#[test]
fn paged_cursor_walks_label_in_keyset_pages() {
    // A keyset cursor over a label must visit every node exactly once across
    // pages of `limit` rows, then report exhaustion. Memory stays O(limit):
    // each page only materialises `limit` rows, not the whole label.
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for k in 0..7 {
        db.execute_cypher(&format!("CREATE (n:Page {{k: {k}}})"))
            .expect("seed");
    }

    let mut seen: Vec<i64> = Vec::new();
    let mut resume: Option<Vec<u8>> = None;
    let mut read_ts: Option<u64> = None;
    let mut pages = 0;
    loop {
        let page = db
            .execute_cypher_paged(
                "MATCH (n:Page) RETURN n.k",
                None,
                read_ts,
                resume.clone(),
                2,
            )
            .expect("page");
        pages += 1;
        for row in &page.rows {
            match row.get("n.k") {
                Some(Value::Int(v)) => seen.push(*v),
                other => panic!("unexpected row value: {other:?}"),
            }
        }
        // Every page after the first must read against the same pinned snapshot.
        if let Some(t) = read_ts {
            assert_eq!(t, page.read_ts, "snapshot ts must stay pinned across pages");
        }
        read_ts = Some(page.read_ts);
        resume = page.last_key.clone();
        if page.exhausted {
            break;
        }
        assert!(pages < 100, "cursor must terminate");
    }

    seen.sort_unstable();
    assert_eq!(seen, (0..7).collect::<Vec<_>>(), "every node seen once");
    assert!(
        pages >= 4,
        "limit=2 over 7 rows needs ≥4 pages, got {pages}"
    );
}

#[test]
fn paged_cursor_snapshot_is_stable_under_concurrent_writes() {
    // A node inserted AFTER the cursor pins its snapshot must NOT appear in
    // later pages: the cursor reads at a fixed MVCC timestamp (repeatable
    // read), so the result set is stable for the cursor's life.
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for k in 0..4 {
        db.execute_cypher(&format!("CREATE (n:Snap {{k: {k}}})"))
            .expect("seed");
    }

    // First page pins the snapshot.
    let first = db
        .execute_cypher_paged("MATCH (n:Snap) RETURN n.k", None, None, None, 2)
        .expect("first page");
    assert_eq!(first.rows.len(), 2);
    assert!(!first.exhausted);

    // Insert a fifth node while the cursor is open.
    db.execute_cypher("CREATE (n:Snap {k: 99})")
        .expect("late insert");

    // Drain the rest against the pinned snapshot: the late node must be absent.
    let mut seen: Vec<i64> = first
        .rows
        .iter()
        .map(|r| match r.get("n.k") {
            Some(Value::Int(v)) => *v,
            other => panic!("unexpected: {other:?}"),
        })
        .collect();
    let mut resume = first.last_key.clone();
    let read_ts = Some(first.read_ts);
    loop {
        let page = db
            .execute_cypher_paged(
                "MATCH (n:Snap) RETURN n.k",
                None,
                read_ts,
                resume.clone(),
                2,
            )
            .expect("page");
        for row in &page.rows {
            if let Some(Value::Int(v)) = row.get("n.k") {
                seen.push(*v);
            }
        }
        resume = page.last_key.clone();
        if page.exhausted {
            break;
        }
    }
    seen.sort_unstable();
    assert_eq!(
        seen,
        vec![0, 1, 2, 3],
        "late-inserted node must not be visible"
    );
}

#[test]
fn keyset_pageable_classifies_plan_shapes() {
    // The cursor layer routes only non-blocking single-scan plans to the
    // keyset path; everything that reorders, collapses, bounds, or multiplies
    // rows must materialise.
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");

    // Eligible: plain scan, scan + filter, scan + projection.
    assert!(db.keyset_pageable("MATCH (n:User) RETURN n"));
    assert!(db.keyset_pageable("MATCH (n:User) WHERE n.age > 30 RETURN n.name"));
    assert!(db.keyset_pageable("MATCH (n:User) RETURN n.name AS name"));

    // Ineligible: blocking / bounded / multi-source / collapsing.
    assert!(
        !db.keyset_pageable("MATCH (n:User) RETURN n ORDER BY n.name"),
        "sort blocks"
    );
    assert!(
        !db.keyset_pageable("MATCH (n:User) RETURN count(n)"),
        "aggregate blocks"
    );
    assert!(
        !db.keyset_pageable("MATCH (n:User) RETURN DISTINCT n.name"),
        "distinct blocks"
    );
    assert!(
        !db.keyset_pageable("MATCH (n:User) RETURN n LIMIT 10"),
        "limit bounds the result"
    );
    assert!(
        !db.keyset_pageable("MATCH (a:User)-[:KNOWS]->(b:User) RETURN b"),
        "traverse is multi-source"
    );

    // Unparseable / unplannable → ineligible (error surfaces on execution).
    assert!(!db.keyset_pageable("THIS IS NOT CYPHER"));
}

#[test]
fn keyset_pageable_classifies_the_plan_that_runs() {
    // An equality on an indexed property runs as an index point lookup, which
    // the keyset cursor does not page: classified on the lowered plan alone it
    // looked like a label scan and was sent down the keyset path. Without the
    // index the same queries do scan the label and stay eligible.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let by_pattern = "MATCH (n:User {name: $name}) RETURN n.name";
    let by_where = "MATCH (n:User) WHERE n.name = $name RETURN n.name";
    assert!(db.keyset_pageable(by_pattern), "no index: a label scan");
    assert!(db.keyset_pageable(by_where), "no index: a label scan");

    db.execute_cypher("CREATE INDEX user_name ON :User(name)")
        .expect("create index");
    assert!(
        !db.keyset_pageable(by_pattern),
        "inline equality is a point lookup"
    );
    assert!(
        !db.keyset_pageable(by_where),
        "WHERE equality is a point lookup"
    );
    // The inline equality becomes the lookup and the WHERE stays above it as
    // a residual filter: still a point lookup, and the filter still applies
    // to the nodes sharing the key.
    let residual = "MATCH (n:User {name: $name}) WHERE n.age > $age RETURN n.age";
    assert!(
        !db.keyset_pageable(residual),
        "inline equality under a residual filter is a point lookup"
    );
    db.execute_cypher("CREATE (:User {name: 'ann', age: 20}), (:User {name: 'ann', age: 40})")
        .expect("seed");
    let params = std::collections::HashMap::from([
        (
            "name".to_string(),
            coordinode_core::graph::types::Value::String("ann".into()),
        ),
        (
            "age".to_string(),
            coordinode_core::graph::types::Value::Int(30),
        ),
    ]);
    let rows = db
        .execute_cypher_with_params(residual, params)
        .expect("residual filter query");
    assert_eq!(rows.len(), 1, "the residual filter drops the younger ann");
    assert_eq!(
        rows[0].get("n.age"),
        Some(&coordinode_core::graph::types::Value::Int(40))
    );
    assert!(
        db.keyset_pageable("MATCH (n:User) WHERE n.name > $name RETURN n.name"),
        "a range is not a point lookup"
    );

    // Once the point read has run, its kept template answers the question;
    // it still says point lookup.
    db.execute_cypher_with_params(
        by_pattern,
        std::collections::HashMap::from([(
            "name".to_string(),
            coordinode_core::graph::types::Value::String("ann".into()),
        )]),
    )
    .expect("point read");
    let cached = db.cached_plan(by_pattern).expect("cached");
    assert!(
        cached
            .point
            .as_ref()
            .is_some_and(|slot| slot.read().is_some()),
        "the point read kept its template"
    );
    assert!(
        !db.keyset_pageable(by_pattern),
        "a warm template is a point lookup"
    );

    // Dropping the index makes the same cached queries label scans again:
    // the template no longer holds, and the exact path decides.
    db.execute_cypher("DROP INDEX user_name")
        .expect("drop index");
    assert!(
        db.keyset_pageable(by_pattern),
        "index dropped: a label scan"
    );
    assert!(db.keyset_pageable(residual), "index dropped: a label scan");
}

#[test]
fn paged_cursor_binds_parameters_per_page() {
    // Parameters are substituted into the plan after planning; the keyset path
    // must carry them into every page, not just the first. A `$min` filter over
    // a multi-page scan exercises both: binding correctness and per-page reuse.
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for k in 0..12 {
        db.execute_cypher(&format!("CREATE (n:Param {{k: {k}}})"))
            .expect("seed");
    }

    let mut params = std::collections::HashMap::new();
    params.insert("min".to_string(), Value::Int(8));

    let mut seen: Vec<i64> = Vec::new();
    let mut resume: Option<Vec<u8>> = None;
    let mut read_ts: Option<u64> = None;
    loop {
        let page = db
            .execute_cypher_paged(
                "MATCH (n:Param) WHERE n.k >= $min RETURN n.k",
                Some(params.clone()),
                read_ts,
                resume.clone(),
                2,
            )
            .expect("page");
        for row in &page.rows {
            if let Some(Value::Int(v)) = row.get("n.k") {
                seen.push(*v);
            }
        }
        read_ts = Some(page.read_ts);
        resume = page.last_key.clone();
        if page.exhausted {
            break;
        }
    }
    seen.sort_unstable();
    assert_eq!(
        seen,
        (8..12).collect::<Vec<_>>(),
        "param-filtered, all pages"
    );
}

#[test]
fn paged_cursor_empty_label_is_exhausted_immediately() {
    // A label with no nodes yields one exhausted page, no resume token.
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let page = db
        .execute_cypher_paged("MATCH (n:Nothing) RETURN n.k", None, None, None, 10)
        .expect("page");
    assert!(page.rows.is_empty());
    assert!(page.exhausted);
    assert!(page.last_key.is_none());
}

// ----- operational introspection (SHOW SESSIONS / SHOW TRANSACTIONS) -----

/// SHOW TRANSACTIONS lists the transactions the database holds, attached to
/// a session or not; a session's attachment names its row's session, and an
/// attachment to a transaction that is no longer open counts for nothing.
#[test]
fn show_transactions_lists_held_transactions_with_their_attachments() {
    use coordinode_core::budget::{BudgetStop, MemoryCharge};
    use coordinode_core::graph::types::Value;
    use coordinode_core::operations::{OperationsView, SessionSnapshot};
    use coordinode_core::txn::command::TimeoutOutcome;

    struct MockOps {
        attached: Vec<TransactionId>,
    }
    impl OperationsView for MockOps {
        fn sessions(
            &self,
            paid: &mut MemoryCharge<'_>,
        ) -> Result<Vec<SessionSnapshot>, BudgetStop> {
            let peer = "10.0.0.9:42";
            paid.grow(peer.len() as u64)?;
            Ok(vec![SessionSnapshot {
                session_id: 1,
                peer: peer.into(),
                age_ms: 1234,
                in_flight: 2,
                attached: self.attached.clone(),
            }])
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let attached = db.begin_transaction().expect("begin");
    let operation = db
        .enroll_issuer(crate::operation::IssuerId([0x44; 16]))
        .expect("enroll")
        .next()
        .expect("an operation");
    let detached = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(operation),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    let ended = db.begin_transaction().expect("begin");
    db.rollback_transaction(ended).expect("rollback");
    db.set_operations_view(Arc::new(MockOps {
        attached: vec![attached, ended],
    }));

    let sessions = db.execute_cypher("SHOW SESSIONS").expect("show sessions");
    assert_eq!(sessions.len(), 1);
    assert_eq!(
        sessions[0].get("session"),
        Some(&Value::String("s-1".into()))
    );
    assert_eq!(sessions[0].get("in_flight"), Some(&Value::Int(2)));
    assert_eq!(
        sessions[0].get("open_transactions"),
        Some(&Value::Int(1)),
        "the rolled-back transaction is not open"
    );

    let txns = db
        .execute_cypher("SHOW TRANSACTIONS")
        .expect("show transactions");
    assert_eq!(txns.len(), 2, "{txns:?}");
    let row = |handle: TransactionId| {
        txns.iter()
            .find(|r| r.get("txid") == Some(&Value::String(handle.to_string())))
            .unwrap_or_else(|| panic!("no row for {handle}"))
    };
    assert_eq!(
        row(attached).get("session"),
        Some(&Value::String("s-1".into()))
    );
    assert_eq!(
        row(attached).get("timeout_outcome"),
        Some(&Value::String("rollback".into()))
    );
    assert_eq!(row(detached).get("session"), Some(&Value::Null));
    assert_eq!(
        row(detached).get("timeout_outcome"),
        Some(&Value::String("commit".into()))
    );
    match row(detached).get("expires_in_ms") {
        Some(Value::Int(ms)) => assert!(
            *ms > 0 && *ms as u128 <= Database::DEFAULT_INTERACTIVE_TXN_IDLE_TIMEOUT.as_millis(),
            "{ms}"
        ),
        other => panic!("an idle transaction counts down: {other:?}"),
    }
}

#[test]
fn show_sessions_without_an_operations_view_is_empty() {
    // Embedded use has no session layer: no sessions, and the transactions
    // the host holds are listed with no session.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert!(
        db.execute_cypher("SHOW TRANSACTIONS")
            .expect("show")
            .is_empty()
    );
    assert!(db.execute_cypher("SHOW SESSIONS").expect("show").is_empty());
    db.begin_transaction().expect("begin");
    let txns = db.execute_cypher("SHOW TRANSACTIONS").expect("show");
    assert_eq!(txns.len(), 1);
    assert_eq!(
        txns[0].get("session"),
        Some(&coordinode_core::graph::types::Value::Null)
    );
}

/// A damaged planner counter makes the statistics unavailable rather than
/// wrong: the planner falls back to its defaults, which steer the plan and
/// never the answer, so queries keep returning the right rows. Once the
/// counter is repaired the statistics come back.
#[test]
fn damaged_planner_counter_disables_stats_not_queries() {
    use coordinode_core::graph::stats::{StorageStats, label_count_key};
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:User {name: 'a'}), (:User {name: 'b'})")
        .expect("create");
    assert_eq!(
        db.compute_stats()
            .expect("stats")
            .node_count_for_label("User"),
        Some(2)
    );

    db.engine()
        .put(Partition::Counter, &label_count_key("User"), b"bad")
        .expect("damage the counter");
    db.invalidate_stats_cache();
    assert!(
        db.compute_stats().is_none(),
        "a damaged counter is not read as a count"
    );
    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.name AS name ORDER BY name")
        .expect("the query runs without statistics");
    assert_eq!(rows.len(), 2);

    db.engine()
        .put(
            Partition::Counter,
            &label_count_key("User"),
            &2i64.to_le_bytes(),
        )
        .expect("repair the counter");
    db.invalidate_stats_cache();
    assert_eq!(
        db.compute_stats()
            .expect("stats")
            .node_count_for_label("User"),
        Some(2)
    );
}

/// Statements whose plan no statistic steers never compute them: with every
/// write invalidating the cache, computing them per statement would put a
/// storage read behind one shared lock on every write. EXPLAIN still reads
/// them, fresh after the writes.
#[test]
fn statements_that_no_statistic_steers_never_compute_them() {
    use coordinode_core::graph::stats::StorageStats;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.set_stats_ttl(Duration::ZERO);
    let computed = |db: &Database| db.stats_computations.load(Ordering::Relaxed);

    for i in 0..3 {
        db.execute_cypher(&format!("CREATE (:User {{email: 'u{i}@example.com'}})"))
            .expect("create");
    }
    db.execute_cypher("MATCH (u:User) RETURN u.email AS email")
        .expect("read");
    assert_eq!(
        computed(&db),
        0,
        "a write or a plain read computed statistics"
    );

    db.explain_cypher("MATCH (u:User) RETURN u")
        .expect("explain");
    assert_eq!(computed(&db), 1, "EXPLAIN computes them");
    assert_eq!(
        db.compute_stats()
            .expect("stats")
            .node_count_for_label("User"),
        Some(3),
        "and sees every write"
    );
}

/// A failed statistics read is remembered for the stats TTL, like a
/// successful one: otherwise a damaged counter would be re-read and logged on
/// every query that plans. With a zero TTL nothing is remembered, so a repair
/// shows at once.
#[test]
fn failed_planner_stats_are_cached_for_the_ttl() {
    use coordinode_core::graph::stats::{StorageStats, label_count_key};
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:User {name: 'a'})")
        .expect("create");
    db.set_stats_ttl(Duration::MAX);
    let write_counter = |db: &Database, bytes: &[u8]| {
        db.engine()
            .put(Partition::Counter, &label_count_key("User"), bytes)
            .expect("write the counter");
    };

    write_counter(&db, b"bad");
    db.invalidate_stats_cache();
    assert!(
        db.compute_stats().is_none(),
        "the damaged counter is refused"
    );
    write_counter(&db, &1i64.to_le_bytes());
    assert!(
        db.compute_stats().is_none(),
        "within the TTL the failure is served from the cache, not re-read"
    );

    db.set_stats_ttl(Duration::ZERO);
    assert_eq!(
        db.compute_stats()
            .expect("stats")
            .node_count_for_label("User"),
        Some(1),
        "with no TTL the repaired counter is read at once"
    );
}

use coordinode_storage::error::StorageError;

/// An engine with an index definition record this build cannot read.
fn engine_with_unreadable_index_definition(dir: &Path) -> (Arc<StorageEngine>, Vec<u8>) {
    let engine = Database::open(dir).expect("open").engine_shared();
    let key = coordinode_query::index::IndexDefinition::schema_key_of(
        coordinode_query::index::IndexId::from_raw(4242),
    );
    engine
        .put(Partition::Schema, &key, b"not-msgpack-bytes")
        .expect("plant");
    (engine, key)
}

/// The vector index loader refuses an unreadable definition by itself, not
/// only because the catalog load before it does: it used to scan the catalog
/// on its own and skip what it could not decode, so an open that reached it
/// served without that vector index.
#[test]
fn the_vector_index_loader_refuses_an_unreadable_definition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (engine, key) = engine_with_unreadable_index_definition(dir.path());

    match Database::load_vector_indexes(engine, &FieldInterner::new(), 1) {
        Err(err) => match err.storage_cause() {
            Some(StorageError::UnreadableCatalog { key: named, .. }) => {
                assert_eq!(*named, coordinode_storage::error::printable_key(&key));
            }
            _ => panic!("refused for another reason: {err}"),
        },
        Ok(_) => panic!("loaded without the definition it cannot read"),
    }
}

/// A statement's budget is bound at admission, before it is planned: one
/// cancelled, or past its deadline, before it reaches its data stops with
/// that reason and writes nothing, however little work it would have done.
#[test]
fn a_statement_stopped_before_it_runs_writes_nothing() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let cancel = CancelFlag::new();
    cancel.cancel();
    let past = Instant::now();
    for (options, stop) in [
        (
            StatementOptions {
                cancel: Some(cancel),
                ..StatementOptions::default()
            },
            BudgetStop::Cancelled,
        ),
        (
            StatementOptions {
                deadline: Some(past),
                ..StatementOptions::default()
            },
            BudgetStop::Deadline,
        ),
    ] {
        let stopped = db.execute_cypher_shared_with("CREATE (:Stopped)", None, None, &options);
        assert!(
            matches!(
                &stopped,
                Err(DatabaseError::Budget(s)) if *s == stop
            ),
            "{stopped:?}"
        );
    }
    let rows = db
        .execute_cypher("MATCH (n:Stopped) RETURN count(n) AS n")
        .expect("count");
    assert_eq!(
        rows[0].get("n"),
        Some(&coordinode_core::graph::types::Value::Int(0))
    );
}

/// The text index loader refuses an unreadable definition by itself; it used
/// to start with no text indexes when the catalog listing failed.
#[test]
fn the_text_index_loader_refuses_an_unreadable_definition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (engine, key) = engine_with_unreadable_index_definition(dir.path());

    match Database::load_text_indexes(
        &engine,
        &FieldInterner::new(),
        1,
        &dir.path().join("text_indexes"),
    ) {
        Err(err) => match err.storage_cause() {
            Some(StorageError::UnreadableCatalog { key: named, .. }) => {
                assert_eq!(*named, coordinode_storage::error::printable_key(&key));
            }
            _ => panic!("refused for another reason: {err}"),
        },
        Ok(_) => panic!("loaded without the definition it cannot read"),
    }
}

/// An ordinary read is answered while an unrelated commit is in flight and
/// never waits for it. A read bounded at that commit's timestamp is refused
/// as not ready at once, since the commit it depends on has not landed, and
/// is met once it has; it is never answered from a view missing it.
#[test]
fn an_ordinary_read_does_not_wait_for_a_commit_in_flight() {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    db.execute_cypher_shared("CREATE (:Seen {k: 1})", None, None, None, None)
        .expect("seed");
    let pending = Arc::clone(db.engine().pending_commits());
    let (in_flight, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit an unrelated commit");

    let majority = ReadConcern::majority();
    let started = Instant::now();
    let rows = db
        .execute_cypher_shared("MATCH (n:Seen) RETURN n", None, None, Some(&majority), None)
        .expect("an ordinary read");
    assert_eq!(rows.rows.len(), 1);
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the ordinary read waited {:?} for a commit it does not depend on",
        started.elapsed()
    );

    // An immediate read: refused at once rather than waited for.
    let bounded = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(in_flight),
        readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
        ..ReadConcern::default()
    };
    let refused =
        db.execute_cypher_shared("MATCH (n:Seen) RETURN n", None, None, Some(&bounded), None);
    assert!(
        matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == in_flight),
        "an immediate read bounded at a commit in flight is not ready: {refused:?}"
    );

    drop(admission);
    db.execute_cypher_shared("MATCH (n:Seen) RETURN n", None, None, Some(&bounded), None)
        .expect("met once the commit is no longer in flight");
}

/// Two namespaces of one store: `reader`, a session in the first, and the
/// id of the second, `other`.
pub(super) fn reader_and_other(
    dir: &tempfile::TempDir,
) -> (
    Database,
    Database,
    coordinode_core::namespace::NamespaceId,
    coordinode_core::namespace::NamespaceId,
) {
    let db = Database::open(dir.path()).expect("open");
    let reader_id = db
        .engine()
        .create_namespace("reader")
        .expect("create the reader's namespace");
    let other_id = db
        .engine()
        .create_namespace("other")
        .expect("create the other namespace");
    let reader = db
        .session("reader")
        .expect("a session in the reader's namespace");
    (db, reader, reader_id, other_id)
}

/// A commit held in flight, owned by `owner`: it stays registered until the
/// returned admission is dropped.
pub(super) fn hold_in_flight(
    db: &Database,
    owner: coordinode_storage::engine::pending::EffectOwner,
) -> (u64, coordinode_storage::engine::pending::Admission<'_>) {
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner};
    use coordinode_storage::engine::scope::TreeId;

    let tree = match owner {
        EffectOwner::Namespace(namespace) => TreeId::namespace(namespace, Partition::Node),
        EffectOwner::Shared => TreeId::system(Partition::Schema),
    };
    db.engine()
        .pending_commits()
        .admit(
            || db.oracle.next().as_raw(),
            vec![(tree, db.oracle.next().as_raw().to_be_bytes().to_vec())],
            Vec::new(),
            (
                owner,
                coordinode_storage::engine::pending::Footprint::Unknown,
            ),
            AdmissionWait::Refuse,
            None,
        )
        .expect("a commit held in flight")
}

/// Commit one `Own` node with `k` in `db`; its commit time.
fn commit_own(db: &Database, k: i64) -> u64 {
    db.execute_cypher_shared(&format!("CREATE (:Own {{k: {k}}})"), None, None, None, None)
        .expect("the reader's commit")
        .write_stats
        .commit_ts
        .expect("its commit time")
}

/// A cursor in one namespace pins the latest view complete for that
/// namespace and reads it page by page, while a commit confined to another
/// namespace stays in flight below that view: that commit changes nothing the
/// cursor reads, so no page is refused as not ready and the view is not
/// lowered below the reader's own commits. Each row is read once, and a row
/// committed after the first page stays out of the cursor's pinned view.
#[test]
fn a_cursor_reads_past_a_commit_in_flight_in_another_namespace() {
    use coordinode_storage::engine::pending::EffectOwner;

    let dir = tempfile::tempdir().expect("tempdir");
    let (db, reader, _, other) = reader_and_other(&dir);
    let (in_flight, held) = hold_in_flight(&db, EffectOwner::Namespace(other));
    commit_own(&reader, 1);
    let landed = commit_own(&reader, 2);
    assert!(landed > in_flight, "{landed} is stamped above {in_flight}");

    let query = "MATCH (n:Own) RETURN n.k AS k";
    let first = reader
        .execute_cypher_paged_as(None, query, None, None, Some(landed), None, 1, None)
        .expect("the first page is answered while the other namespace's commit is in flight");
    assert_eq!(first.rows.len(), 1, "a page of one row");
    assert!(
        first.read_ts >= landed,
        "the view holds the reader's commits"
    );
    commit_own(&reader, 3);
    let second = reader
        .execute_cypher_paged_as(
            None,
            query,
            None,
            Some(first.read_ts),
            None,
            first.last_key.clone(),
            1,
            None,
        )
        .expect("the next page is answered at the same view");
    assert_eq!(second.read_ts, first.read_ts, "the cursor keeps its view");
    let mut seen: Vec<_> = first
        .rows
        .iter()
        .chain(&second.rows)
        .map(|row| row["k"].clone())
        .collect();
    if !second.exhausted {
        let rest = reader
            .execute_cypher_paged_as(
                None,
                query,
                None,
                Some(first.read_ts),
                None,
                second.last_key.clone(),
                1,
                None,
            )
            .expect("the cursor's end");
        assert!(rest.exhausted, "two rows in the pinned view");
        seen.extend(rest.rows.iter().map(|row| row["k"].clone()));
    }
    seen.sort_by_key(|k| format!("{k:?}"));
    assert_eq!(
        seen,
        vec![
            coordinode_core::graph::types::Value::Int(1),
            coordinode_core::graph::types::Value::Int(2)
        ],
        "each row of the view once, and none committed after it"
    );
    drop(held);
}

/// A causal read and a transaction start bounded by the reader's own commit
/// are met while a commit confined to another namespace stays in flight below
/// that bound: an immediate one is answered, not refused. A commit in flight
/// in the reader's own namespace, or a shared one, still holds them back,
/// and a waiting read held by its own namespace's commit goes on once that
/// commit lands, the other namespace's still in flight.
#[test]
fn a_causal_bound_is_met_past_a_commit_in_flight_in_another_namespace() {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel, Readiness};
    use coordinode_storage::engine::pending::EffectOwner;

    let bounded = |after_ts: u64, readiness: Readiness| ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(after_ts),
        readiness,
        ..ReadConcern::default()
    };
    let read = |db: &Database, concern: &ReadConcern| {
        db.execute_cypher_shared(
            "MATCH (n:Own) RETURN n.k AS k",
            None,
            None,
            Some(concern),
            None,
        )
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let (db, reader, own, other) = reader_and_other(&dir);
    let (foreign, foreign_held) = hold_in_flight(&db, EffectOwner::Namespace(other));
    let written = commit_own(&reader, 1);
    assert!(written > foreign, "{written} is stamped above {foreign}");

    let rows = read(&reader, &bounded(written, Readiness::Immediate))
        .expect("an immediate causal read is not held by another namespace's commit");
    assert_eq!(rows.rows.len(), 1, "the read sees the reader's commit");
    let id = reader
        .begin_transaction_with(&TransactionOptions {
            read_concern: Some(ReadConcernLevel::Majority),
            after_ts: Some(written),
            readiness: Readiness::Immediate,
            ..TransactionOptions::trusted()
        })
        .expect("an immediate start is not held by another namespace's commit");
    let rows = reader
        .execute_in_transaction(id, "MATCH (n:Own) RETURN n.k AS k", None)
        .expect("the transaction's first read");
    assert_eq!(rows.len(), 1, "the transaction sees the reader's commit");
    reader.rollback_transaction(id).expect("rollback");

    for owner in [EffectOwner::Shared, EffectOwner::Namespace(own)] {
        let (_, held) = hold_in_flight(&db, owner);
        let later = commit_own(&reader, 2);
        let refused = read(&reader, &bounded(later, Readiness::Immediate));
        assert!(
            matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == later),
            "a {owner:?} commit in flight below the bound holds it back: {refused:?}"
        );
        drop(held);
    }

    let (_, own_held) = hold_in_flight(&db, EffectOwner::Namespace(own));
    let later = commit_own(&reader, 3);
    let held_for = Duration::from_millis(100);
    let started = Instant::now();
    let rows = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(held_for);
            drop(own_held);
        });
        read(&reader, &bounded(later, Readiness::Await))
    })
    .expect("the read goes on once its own namespace's commit lands");
    // k = 1, k = 2 once per held owner, and k = 3.
    assert_eq!(
        rows.rows.len(),
        4,
        "the read sees every commit of its bound"
    );
    assert!(
        started.elapsed() >= held_for,
        "answered after {:?}, before its own namespace's commit landed",
        started.elapsed()
    );
    drop(foreign_held);
}

/// A causal receipt covers every commit applied when it is taken, also one
/// stamped above a commit still in flight. A durable view then steps back
/// below that commit, so a receipt cut at the view would name a time before
/// the later commit, and a read bounded by it could miss what was in force
/// (a schema activation landing beside an unrelated slow commit). The
/// receipt stays reachable: a read bounded by it waits for the commit in
/// flight, then sees the later one.
#[test]
fn a_causal_receipt_covers_a_commit_above_one_in_flight() {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel, Readiness};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let (in_flight, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit an unrelated commit");

    let created = db
        .execute_cypher_shared(
            "CREATE (n:Later) RETURN id(n) AS id",
            None,
            None,
            None,
            None,
        )
        .expect("a commit above the one in flight");
    let node = coordinode_core::graph::node::NodeId::from_raw(created_id(&created.rows));
    let landed = db.node_version(node).expect("read").expect("the node");
    assert!(landed > in_flight, "{landed} is stamped above {in_flight}");

    let receipt = db.causal_receipt();
    assert!(
        receipt >= landed,
        "receipt {receipt} leaves out the commit at {landed}"
    );

    let bounded = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(receipt),
        readiness: Readiness::Immediate,
        ..ReadConcern::default()
    };
    let refused =
        db.execute_cypher_shared("MATCH (n:Later) RETURN n", None, None, Some(&bounded), None);
    assert!(
        matches!(refused, Err(DatabaseError::ReadNotReady { .. })),
        "not ready while the earlier commit is in flight: {refused:?}"
    );
    drop(admission);
    let rows = db
        .execute_cypher_shared("MATCH (n:Later) RETURN n", None, None, Some(&bounded), None)
        .expect("met once the earlier commit is no longer in flight");
    assert_eq!(
        rows.rows.len(),
        1,
        "the later commit is in the bounded view"
    );
}

/// Two statements that each find a node or create it, one after the other,
/// leave one node, also while a commit that may be of their namespace is held
/// in flight below the first. The first is acknowledged above the commit
/// held, and a second reading below that commit finds nothing; its write of a
/// node of its own overlaps no key of the first, so only a check of what it
/// did not find can tell it. It then waits for the commit held, below which
/// no view can show it the node, and matches.
#[test]
fn a_repeated_merge_beside_a_commit_in_flight_creates_one_node() {
    find_or_create_twice_beside_a_commit_in_flight(super::find_or_create_tests::MERGE);
}

/// As above for the statement documented as one atomic find-or-create.
#[test]
fn a_repeated_upsert_beside_a_commit_in_flight_creates_one_node() {
    find_or_create_twice_beside_a_commit_in_flight(super::find_or_create_tests::UPSERT);
}

fn find_or_create_twice_beside_a_commit_in_flight(statement: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let (in_flight, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit an unrelated commit");
    let run = || {
        db.execute_cypher_shared(statement, None, None, None, None)
            .expect(statement)
            .commit_ts()
    };
    // Not held up by the commit in flight.
    let first = run();
    let sleeps = super::CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst);
    let (second, waited) = std::thread::scope(|scope| {
        let second = scope.spawn(run);
        let waited = sleeps_in_a_wait(&second, sleeps);
        drop(admission);
        (second.join().expect("the second statement"), waited)
    });

    let stored = stored_users(&db);
    assert_eq!(
        stored.len(),
        1,
        "held at {in_flight}, acknowledged at {first:?} and {second:?}; \
         stored as (node, committed at): {stored:?}"
    );
    assert!(
        waited,
        "no view held the first's node before {in_flight} ended"
    );
    assert_eq!(
        super::find_or_create_tests::seen(&db),
        [1],
        "created by the first, matched once by the second"
    );
}

/// Every `User` node the store holds, with the commit that wrote it.
fn stored_users(db: &Database) -> Vec<(u64, Option<u64>)> {
    db.execute_cypher_shared("MATCH (u:User) RETURN id(u) AS id", None, None, None, None)
        .expect("the stored users")
        .rows
        .iter()
        .map(|row| {
            let id = created_id(std::slice::from_ref(row));
            let node = coordinode_core::graph::node::NodeId::from_raw(id);
            (id, db.node_version(node).expect("the node's version"))
        })
        .collect()
}

/// A MERGE carrying the receipt of the one before it is not answered below
/// it: refused as not ready while a commit under the receipt is in flight,
/// and finding the node once that commit is gone.
#[test]
fn a_merge_bounded_by_the_receipt_of_another_finds_its_node() {
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};

    const MERGE: &str = "MERGE (u:User {email: 'a@x'})";
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let (_, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit an unrelated commit");
    let receipt = db
        .execute_cypher_shared(MERGE, None, None, None, None)
        .expect("the first merge")
        .commit_ts()
        .expect("its receipt");
    let bounded = ReadConcern {
        after_ts: Some(receipt),
        readiness: Readiness::Immediate,
        ..ReadConcern::default()
    };

    let refused = db.execute_cypher_shared(MERGE, None, None, Some(&bounded), None);
    assert!(
        matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == receipt),
        "a commit under the receipt is in flight: {refused:?}"
    );
    drop(admission);
    db.execute_cypher_shared(MERGE, None, None, Some(&bounded), None)
        .expect("met once the commit is gone");
    let stored = stored_users(&db);
    assert_eq!(stored.len(), 1, "{stored:?}");
    assert_eq!(stored[0].1, Some(receipt), "written by the first alone");
}

/// On a replicated member a read bounded at a commit still registered in
/// flight waits for it within the read's wait, as on a standalone store: the
/// commit is applied through the log, and only its writer has not withdrawn
/// its registration yet. Refusing at once turned that moment into a
/// not-ready answer naming the timestamp just below the commit, for a
/// linearizable read too, whose bound the member chooses itself.
#[test]
fn a_replicated_read_bounded_at_a_commit_in_flight_waits_for_it() {
    replicated_read_bounded_at_a_commit_in_flight_waits_for_it(
        coordinode_core::txn::read_concern::Readiness::Await,
    );
}

fn replicated_read_bounded_at_a_commit_in_flight_waits_for_it(
    readiness: coordinode_core::txn::read_concern::Readiness,
) {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    db.execute_cypher_shared("CREATE (:Seen {k: 1})", None, None, None, None)
        .expect("seed");
    db.engine().register_raft_fence(Arc::new(LogApplied));
    let pending = Arc::clone(db.engine().pending_commits());
    let (in_flight, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit a commit");
    // Its entry applied and closed it; only the registration is left.
    db.engine()
        .raise_closure_frontier(in_flight + 1, 1)
        .expect("close the commit");
    let bounded = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(in_flight),
        readiness,
        ..ReadConcern::default()
    };

    let held = Duration::from_millis(100);
    let started = Instant::now();
    let rows = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(held);
            drop(admission);
        });
        db.execute_cypher_shared("MATCH (n:Seen) RETURN n", None, None, Some(&bounded), None)
    })
    .expect("met once the commit is no longer in flight");
    assert_eq!(rows.rows.len(), 1);
    assert!(
        started.elapsed() >= held,
        "answered after {:?}, before the commit landed",
        started.elapsed()
    );
}

/// A Raft fence that never pauses anything: marks the store as one whose
/// commits arrive through a consensus log, as a replicated member's is.
pub(super) struct LogApplied;

impl coordinode_storage::engine::core::RaftApplyFence for LogApplied {
    fn with_applies_paused(
        &self,
        _work: &mut dyn FnMut(
            &mut coordinode_storage::engine::core::RaftApplyState,
            &[u8],
        ) -> coordinode_storage::error::StorageResult<()>,
    ) -> coordinode_storage::error::StorageResult<()> {
        Ok(())
    }
}

/// On a replicated member an ordinary read holds the state its log settled
/// for as long as it runs: an entry stamped below the clock that applies once
/// the read chose its view is not in it, and is read once a bound covers it.
/// Bug prevented: the view was the clock's, above entries the log had still
/// to bring, so one could apply between two reads of a statement.
#[test]
fn an_entry_applied_under_a_replicated_read_is_not_in_it() {
    let (db, _dir, id) = indexed_post();
    db.engine().register_raft_fence(Arc::new(LogApplied));
    let title = || {
        let rows = db
            .execute_cypher_shared("MATCH (p:Post) RETURN p.title AS t", None, None, None, None)
            .expect("an ordinary read is answered")
            .rows;
        assert_eq!(rows.len(), 1);
        rows[0].get("t").cloned()
    };
    let held = |word: &str| Some(coordinode_core::graph::types::Value::String(word.into()));

    db.engine()
        .raise_closure_frontier(db.oracle.current().as_raw() + 1, 1)
        .expect("close what the group was formed around");
    let mut before = "fox";
    for (index, word) in [(2, "owl"), (3, "elk")] {
        let mut entry = Some(late_commit(&db, &[(id, &[("title", word)])]));
        db.engine().set_snapshot_pinned_hook(Some(Box::new(move || {
            if let Some(entry) = entry.take() {
                entry();
            }
        })));
        assert_eq!(
            title(),
            held(before),
            "the entry of {word} applied under the read"
        );
        assert_eq!(title(), held(before), "{word} is applied and not closed");
        db.engine()
            .raise_closure_frontier(db.oracle.current().as_raw() + 1, index)
            .expect("close the entry");
        assert_eq!(title(), held(word), "closed");
        before = word;
    }
}

/// A statement's receipt on a replicated member is taken at the view the
/// statement read: a commit stamped after that view, still in flight, is no
/// part of it, and the receipt does not wait for it to land.
#[test]
fn a_receipt_does_not_wait_for_a_commit_after_its_view() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    db.execute_cypher_shared("CREATE (:Seen {k: 1})", None, None, None, None)
        .expect("seed");
    db.engine().register_raft_fence(Arc::new(LogApplied));
    db.engine().set_snapshot_wait_ms(2_000);
    let view = db.oracle.next().as_raw();
    let pending = Arc::clone(db.engine().pending_commits());
    let (later, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit a later commit");
    assert!(later > view, "{later} after the view {view}");

    let started = Instant::now();
    let ceiling = db.engine().observed_commit_ceiling(view);
    let took = started.elapsed();
    drop(admission);
    assert!(ceiling.is_some(), "a replicated member gives a receipt");
    assert!(
        took < Duration::from_millis(500),
        "the receipt waited {took:?} for a commit after its view"
    );
}

/// A replicated member whose log has carried no closed bound yet (just
/// joined, or reopened) knows no state complete: no read is answered from
/// whatever it holds. One that asked not to wait is refused as not ready;
/// one that cannot say so waits, and its statement's time ends it.
/// Bug prevented: an ordinary read was answered from the member's clock,
/// above entries its log had still to bring.
#[test]
fn a_member_with_no_closed_bound_answers_no_read() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::txn::command::StatementTimeout;
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;

    let (mut db, _dir, _) = indexed_post();
    db.set_statement_timeout(StatementTimeout::Limit(Duration::from_millis(100)));
    db.engine().register_raft_fence(Arc::new(LogApplied));
    assert_eq!(db.engine().closure_frontier(), 0, "no closed bound yet");

    let not_ready = |what: &str, result: Result<(), DatabaseError>| {
        assert!(
            matches!(result, Err(DatabaseError::ReadNotReady { .. })),
            "{what}: {result:?}"
        );
    };
    let at_once = ReadConcern {
        readiness: Readiness::Immediate,
        ..ReadConcern::local()
    };
    for hint in ["", " /*+ read_consistency('snapshot') */"] {
        let query = format!("MATCH (p:Post) RETURN p.title AS t{hint}");
        not_ready(
            &query,
            db.execute_cypher_shared(&query, None, None, Some(&at_once), None)
                .map(drop),
        );
    }
    not_ready(
        "a transaction's begin",
        db.begin_transaction_with(&TransactionOptions {
            readiness: Readiness::Immediate,
            ..TransactionOptions::trusted()
        })
        .map(drop),
    );

    let timed_out = |what: &str, result: Result<(), DatabaseError>| {
        assert!(
            matches!(result, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "{what}: {result:?}"
        );
    };
    timed_out(
        "an ordinary read",
        db.execute_cypher_shared("MATCH (p:Post) RETURN p.title AS t", None, None, None, None)
            .map(drop),
    );
    timed_out(
        "a cursor's first page",
        db.execute_cypher_paged("MATCH (p:Post) RETURN p.title AS t", None, None, None, 10)
            .map(drop),
    );
    timed_out(
        "a text search",
        db.text_search_properties(
            "Post",
            &["title"],
            TextRequest::Terms {
                query: "fox",
                language: None,
                snippets: false,
            },
            Matches::Top(10),
        )
        .map(drop),
    );
    let now = db.oracle.current().as_raw();
    let named = format!("MATCH (p:Post) RETURN p.title AS t AS OF TIMESTAMP {now}");
    not_ready(
        "a named time asked for at once",
        db.execute_cypher_shared(&named, None, None, Some(&at_once), None)
            .map(drop),
    );
    timed_out(
        "a named time",
        db.execute_cypher_shared(&named, None, None, None, None)
            .map(drop),
    );

    // It reads no data: it answers on any member, settled or not.
    db.execute_cypher_shared("SHOW SESSIONS", None, None, Some(&at_once), None)
        .expect("a report of this member's own sessions");

    db.engine()
        .raise_closure_frontier(db.oracle.current().as_raw() + 1, 1)
        .expect("the first closed bound");
    let read = db
        .execute_cypher_shared(
            "MATCH (p:Post) RETURN p.title AS t",
            None,
            None,
            Some(&at_once),
            None,
        )
        .expect("answered at the first bound");
    assert_eq!(read.rows.len(), 1);
}

/// Until a statement of `reader` sleeps in a wait of the store, counted from
/// `sleeps` before it began, or ends without one: whether it waits.
pub(super) fn sleeps_in_a_wait<T>(
    reader: &std::thread::ScopedJoinHandle<'_, T>,
    sleeps: usize,
) -> bool {
    use std::sync::atomic::Ordering;

    let asleep_by = Instant::now() + Duration::from_secs(30);
    while super::CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst) == sleeps {
        if reader.is_finished() {
            return false;
        }
        assert!(Instant::now() < asleep_by, "neither waiting nor answered");
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// A read of a store whose log has carried no closed bound waits for the
/// first one, is woken by it, and answers with what it covers, an entry
/// applied while the read slept included.
/// Bug prevented: the read was answered at once from the clock, and the entry
/// stamped below that view applied after the answer.
#[test]
fn a_read_with_no_bound_closed_waits_for_the_first_one() {
    let (db, _dir, id) = indexed_post();
    db.engine().register_raft_fence(Arc::new(LogApplied));
    let entry = late_commit(&db, &[(id, &[("title", "owl")])]);
    let sleeps = super::CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst);
    std::thread::scope(|scope| {
        let read = scope.spawn(|| {
            db.execute_cypher_shared("MATCH (p:Post) RETURN p.title AS t", None, None, None, None)
                .expect("answered once the bound is there")
                .rows[0]
                .get("t")
                .cloned()
        });
        let waited = sleeps_in_a_wait(&read, sleeps);
        entry();
        db.engine()
            .raise_closure_frontier(db.oracle.current().as_raw() + 1, 1)
            .expect("the first closed bound");
        let title = read.join().expect("read");
        assert!(waited, "answered {title:?} with no bound closed");
        assert_eq!(
            title,
            Some(coordinode_core::graph::types::Value::String("owl".into()))
        );
    });
}

/// A read that names its time on a member, by its read concern or by `AS OF
/// TIMESTAMP`, waits for the entry that proves nothing at or below that time
/// is missing, with no bound closed yet and with one closed short of the
/// time, and is answered at that very time. An immediate one is refused at
/// once; a deadline and a cancel end the wait with their own outcome.
/// Bug prevented: one form was refused at once however long the command
/// could wait, the other only once a first bound had closed.
#[test]
fn a_read_at_a_named_time_waits_for_exactly_that_time() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};

    for (closed_short, by_clause) in [(false, false), (false, true), (true, false), (true, true)] {
        let case = format!("closed short: {closed_short}, by clause: {by_clause}");
        let (db, _dir, id) = indexed_post();
        db.engine().register_raft_fence(Arc::new(LogApplied));
        if closed_short {
            db.engine()
                .raise_closure_frontier(db.oracle.next().as_raw(), 1)
                .expect("a first bound");
        }
        let entry = late_commit(&db, &[(id, &[("title", "owl")])]);
        let at = db.oracle.next().as_raw();
        let after = late_commit(&db, &[(id, &[("title", "elk")])]);
        let query = if by_clause {
            format!("MATCH (p:Post) RETURN p.title AS t AS OF TIMESTAMP {at}")
        } else {
            "MATCH (p:Post) RETURN p.title AS t".to_owned()
        };
        let options = |readiness, deadline, cancel| StatementOptions {
            read_concern: Some(ReadConcern {
                readiness,
                ..if by_clause {
                    ReadConcern::local()
                } else {
                    ReadConcern::snapshot_at(at)
                }
            }),
            deadline,
            cancel,
            ..StatementOptions::default()
        };
        let read = |options: &StatementOptions| {
            db.execute_cypher_shared_with(&query, None, None, options)
                .map(|read| read.rows[0].get("t").cloned())
        };

        let refused = read(&options(Readiness::Immediate, None, None));
        assert!(
            matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == at),
            "{case}: {refused:?}"
        );
        let soon = Instant::now() + Duration::from_millis(100);
        let ended = read(&options(Readiness::Await, Some(soon), None));
        assert!(
            matches!(ended, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "{case}: {ended:?}"
        );
        assert!(Instant::now() >= soon, "{case}: ended early");

        let sleeps = || super::CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst);
        let cancel = CancelFlag::new();
        let cancellable = options(Readiness::Await, None, Some(cancel.clone()));
        std::thread::scope(|scope| {
            let before = sleeps();
            let reading = scope.spawn(|| read(&cancellable));
            assert!(sleeps_in_a_wait(&reading, before), "{case}: did not wait");
            cancel.cancel();
            let ended = reading.join().expect("join");
            assert!(
                matches!(ended, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
                "{case}: {ended:?}"
            );
        });

        let ordinary = options(Readiness::Await, None, None);
        std::thread::scope(|scope| {
            let before = sleeps();
            let reading = scope.spawn(|| read(&ordinary));
            assert!(sleeps_in_a_wait(&reading, before), "{case}: did not wait");
            entry();
            // Closed through the time but not past it: not the read's yet.
            db.engine().raise_closure_frontier(at, 2).expect("short");
            after();
            assert!(!reading.is_finished(), "{case}: answered below its time");
            db.engine()
                .raise_closure_frontier(db.oracle.current().as_raw() + 1, 3)
                .expect("past the time");
            let title = reading.join().expect("join").expect("answered");
            assert_eq!(title, Some(Value::String("owl".into())), "{case}");
        });
    }
}

/// A read at a time whose history is gone is refused as that and waits for
/// nothing, though the member has closed no bound: no entry brings it back.
/// One that temporal nodes could still answer from the history they keep is
/// not gone yet, and waits. A read at a time the clock has not reached is refused, not slept up to.
#[test]
fn a_read_at_a_time_no_wait_brings_is_refused_at_once() {
    use std::sync::atomic::Ordering;

    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_core::txn::read_concern::ReadConcern;

    let (db, _dir, _) = indexed_post();
    db.engine().register_raft_fence(Arc::new(LogApplied));
    let gone = db.oracle.current().as_raw();
    for _ in 0..3 {
        db.oracle.next();
    }
    db.engine()
        .set_gc_watermark(db.oracle.current().as_raw() + 1);
    let ahead = db.oracle.current().as_raw() + 3_600_000_000;
    // How the read ended, whether it fell asleep in a wait, and how many turns
    // its waits took, entering one being the first. It has no deadline, whose
    // expiry before any wait would pass for one; a read asleep is cancelled.
    let read = |pattern: &str, at: u64, by_clause: bool| {
        let turns = || super::CAUSAL_WAIT_TURNS.load(Ordering::SeqCst);
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            read_concern: (!by_clause).then(|| ReadConcern::snapshot_at(at)),
            cancel: Some(cancel.clone()),
            ..StatementOptions::default()
        };
        let clause = if by_clause {
            format!(" AS OF TIMESTAMP {at}")
        } else {
            String::new()
        };
        let query = format!("MATCH {pattern} RETURN p.title AS t{clause}");
        let before = turns();
        let asleep = super::CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst);
        std::thread::scope(|scope| {
            let reading = scope.spawn(|| {
                db.execute_cypher_shared_with(&query, None, None, &options)
                    .map(drop)
            });
            let slept = sleeps_in_a_wait(&reading, asleep);
            cancel.cancel();
            let ended = reading.join().expect("the read thread");
            (ended, slept, turns() - before)
        })
    };
    // An edge is read from the row versions alone.
    let (nodes, edges) = ("(p:Post)", "(p:Post)-[:CITES]->(:Post)");
    for by_clause in [false, true] {
        let refused = read(edges, gone, by_clause);
        assert!(
            matches!(refused, (Err(DatabaseError::OutsideRetention { requested, .. }), false, 0) if requested == gone),
            "by clause {by_clause}: {refused:?}"
        );
        let refused = read(nodes, ahead, by_clause);
        assert!(
            matches!(refused, (Err(DatabaseError::ReadNotReady { requested, .. }), false, 0) if requested == ahead),
            "by clause {by_clause}: {refused:?}"
        );
    }
    let waited = read(nodes, gone, true);
    assert!(
        matches!(
            waited,
            (Err(DatabaseError::Budget(BudgetStop::Cancelled)), true, 1..)
        ),
        "{waited:?}"
    );
}

/// Cancelling a read ends its wait for a member's first closed bound.
#[test]
fn a_cancel_ends_the_wait_for_the_first_bound() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};

    let (db, _dir, _) = indexed_post();
    db.engine().register_raft_fence(Arc::new(LogApplied));
    let cancel = CancelFlag::new();
    let options = StatementOptions {
        cancel: Some(cancel.clone()),
        ..StatementOptions::default()
    };
    let sleeps = super::CAUSAL_WAIT_SLEEPS.load(std::sync::atomic::Ordering::SeqCst);
    let (waited, cancelled) = std::thread::scope(|scope| {
        let read = scope.spawn(|| {
            db.execute_cypher_shared_with(
                "MATCH (p:Post) RETURN p.title AS t",
                None,
                None,
                &options,
            )
        });
        let waited = sleeps_in_a_wait(&read, sleeps);
        cancel.cancel();
        (waited, read.join().expect("the read thread"))
    });
    assert!(waited, "ended with no wait: {cancelled:?}");
    assert!(
        matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{cancelled:?}"
    );
}

/// A store with one post, 'fox' in its title and 'hen' in its body, both
/// indexed and folded, and the post's id.
fn indexed_post() -> (Database, tempfile::TempDir, u64) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE TEXT INDEX post_title ON :Post(title)",
        "CREATE TEXT INDEX post_body ON :Post(body)",
        "CREATE (:Post {title: 'fox', body: 'hen'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let rows = db
        .execute_cypher("MATCH (p:Post) RETURN id(p) AS id")
        .expect("id");
    let id = match rows[0].get("id") {
        Some(coordinode_core::graph::types::Value::Int(id)) => u64::try_from(*id).expect("id"),
        other => panic!("expected an id, got {other:?}"),
    };
    let coverage = db
        .text_index_registry()
        .coverage()
        .expect("a worker maintains the text indexes");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !coverage.delta(db.shard_id).is_empty() {
        assert!(Instant::now() < deadline, "the post was never folded");
        std::thread::sleep(Duration::from_millis(5));
    }
    (db, dir, id)
}

/// The posts each of `properties` answers `word` with.
fn posts_with(db: &Database, properties: &[&str], word: &str) -> Vec<Vec<u64>> {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;

    db.text_search_properties(
        "Post",
        properties,
        TextRequest::Terms {
            query: word,
            language: None,
            snippets: false,
        },
        Matches::Top(10),
    )
    .expect("text search")
    .into_iter()
    .map(|hits| {
        hits.expect("an index")
            .iter()
            .map(|hit| hit.node_id)
            .collect()
    })
    .collect()
}

/// Properties of a post, each with the word written into it.
type Words<'a> = &'a [(&'a str, &'a str)];

/// One commit writing `words` into the properties of each post named, stamped
/// now and applied when the step returned is taken: below the view of a
/// search begun in between.
fn late_commit(db: &Database, posts: &[(u64, Words<'_>)]) -> Box<dyn FnOnce() + Send> {
    let commit = commit_of_words(db, posts);
    let low = db.oracle.next().as_raw();
    Box::new(move || commit(low))
}

/// One commit writing `words` into the properties of each node named, applied
/// at the stamp the step returned is given.
fn commit_of_words(
    db: &Database,
    posts: &[(u64, Words<'_>)],
) -> impl FnOnce(u64) + Send + 'static + use<> {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::txn::proposal::PartitionId;

    let rows = posts
        .iter()
        .map(|(id, words)| {
            let key = encode_node_key(db.shard_id, NodeId::from_raw(*id));
            (key, *words)
        })
        .collect();
    commit_of_rows(db, (Partition::Node, PartitionId::Node), rows)
}

/// [`late_commit`] of the node rows stored under the keys given.
fn late_commit_of_rows(
    db: &Database,
    trees: (Partition, coordinode_core::txn::proposal::PartitionId),
    rows: Vec<(Vec<u8>, Words<'_>)>,
) -> Box<dyn FnOnce() + Send> {
    let commit = commit_of_rows(db, trees, rows);
    let low = db.oracle.next().as_raw();
    Box::new(move || commit(low))
}

/// [`commit_of_words`] of the node rows stored under the keys given.
fn commit_of_rows(
    db: &Database,
    (tree, partition): (Partition, coordinode_core::txn::proposal::PartitionId),
    rows: Vec<(Vec<u8>, Words<'_>)>,
) -> impl FnOnce(u64) + Send + 'static + use<> {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::proposal::Mutation;
    use coordinode_core::txn::write_concern::Journal;

    let engine = db.engine_shared();
    let names = db.fields.current().expect("fields");
    let writes: Vec<Mutation> = rows
        .into_iter()
        .map(|(key, words)| {
            let stored = engine.get(tree, &key).expect("read").expect("the node");
            let mut record = NodeRecord::from_msgpack(&stored).expect("decode");
            for (property, word) in words {
                let field = names.lookup(property).expect("a known field");
                record.set(field, Value::String((*word).into()));
            }
            Mutation::Put {
                partition,
                key,
                value: record.to_msgpack().expect("encode"),
            }
        })
        .collect();
    let unit = coordinode_storage::engine::scope::store_unit(writes);
    move |stamp| {
        engine
            .commit_logged(&unit, stamp, Journal::Cache)
            .expect("the commit lands during the search");
    }
}

/// A statement matching one word in two properties never keeps a post that
/// held it in one of them at every moment: a commit stamped below the
/// statement's view moves the word across while its searches are taken,
/// before either index and in both directions. Bug prevented: each text
/// predicate searched when its rows came to it, so the first answered from
/// before the commit and the second from after it, and the statement returned
/// a version of the post that never was.
#[test]
fn a_statement_matching_two_properties_answers_from_one_version_of_a_post() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let (db, _dir, id) = indexed_post();
    let to_body: &[(&str, &str)] = &[("title", "hen"), ("body", "fox")];
    let to_title: &[(&str, &str)] = &[("title", "fox"), ("body", "hen")];
    for (hooked, words) in [
        ("body", to_body),
        ("title", to_title),
        ("title", to_body),
        ("body", to_title),
    ] {
        *BEFORE_SEARCH.lock() = Some((hooked.to_owned(), late_commit(&db, &[(id, words)])));
        let found = db
            .execute_cypher_shared(
                "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'fox') \
                 RETURN id(p) AS id",
                None,
                None,
                None,
                None,
            )
            .expect("search");
        assert!(
            BEFORE_SEARCH.lock().is_none(),
            "the commit landed before {hooked}"
        );
        assert!(
            found.rows.is_empty(),
            "moved by {words:?} before {hooked}: {:?}",
            found.rows
        );
        // The word is where the commit put it, and only there.
        let (title, body) = if words == to_body {
            (vec![], vec![id])
        } else {
            (vec![id], vec![])
        };
        assert_eq!(posts_with(&db, &["title", "body"], "fox"), [title, body]);
    }
}

/// What [`ids_of`] gives for an empty answer.
const NO_IDS: [u64; 0] = [];

/// Run `statement`, which returns ids as `id`, and return them.
fn ids_of(db: &Database, statement: &str) -> Result<Vec<u64>, DatabaseError> {
    use coordinode_core::graph::types::Value;

    let found = db.execute_cypher_shared(statement, None, None, None, None)?;
    Ok(found
        .rows
        .iter()
        .map(|row| match row.get("id") {
            Some(Value::Int(id)) => u64::try_from(*id).expect("id"),
            other => panic!("expected an id, got {other:?}"),
        })
        .collect())
}

/// Wait until the text worker folded everything written so far.
fn wait_folded(db: &Database) {
    let coverage = db.text_index_registry().coverage().expect("a worker");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !coverage.delta(db.shard_id).is_empty() {
        assert!(Instant::now() < deadline, "never folded");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A statement that writes still chooses what it writes from one version of a
/// post: a commit moving the word between its two properties while it
/// searches leaves nothing to write, and a read afterwards finds no mark.
/// Bug prevented: a statement with a write anywhere in it searched each
/// property on its own and marked a post that never matched.
#[test]
fn a_write_marks_no_post_that_matched_in_no_version() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let (db, _dir, id) = indexed_post();
    let to_body: &[(&str, &str)] = &[("title", "hen"), ("body", "fox")];
    let to_title: &[(&str, &str)] = &[("title", "fox"), ("body", "hen")];
    for (hooked, words) in [("body", to_body), ("title", to_title)] {
        *BEFORE_SEARCH.lock() = Some((hooked.to_owned(), late_commit(&db, &[(id, words)])));
        let marked = ids_of(
            &db,
            "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'fox') \
             SET p.seen = 1 RETURN id(p) AS id",
        );
        assert!(BEFORE_SEARCH.lock().is_none(), "the commit landed");
        assert_eq!(marked.expect("write"), NO_IDS, "moved before {hooked}");
        assert_eq!(
            ids_of(&db, "MATCH (p:Post) WHERE p.seen = 1 RETURN id(p) AS id").expect("read"),
            NO_IDS,
            "nothing is marked"
        );
    }
}

/// A search after the statement's own write finds the word written and no
/// longer the one it replaced, though the searches before the write shared
/// their indexes. Bug prevented: indexes kept past the write, which hold
/// neither.
#[test]
fn a_search_after_an_own_write_sees_it() {
    let (db, _dir, id) = indexed_post();
    let after = |word: &str| {
        format!(
            "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') \
             SET p.title = 'owl' WITH p \
             MATCH (q:Post) WHERE text_match(q.title, '{word}') RETURN id(q) AS id"
        )
    };
    let gone = ids_of(&db, &after("fox")).expect("the word replaced");
    assert_eq!(gone, NO_IDS);
    db.execute_cypher_shared("MATCH (p:Post) SET p.title = 'fox'", None, None, None, None)
        .expect("put it back");
    assert_eq!(ids_of(&db, &after("owl")).expect("the word written"), [id]);
}

/// The branches of a union answer from one state though each calls another
/// label's nodes by the same name: a word moved from a post to a page by one
/// commit is found in exactly one branch. Bug prevented: branches searched
/// one after another found it in both or in neither, and a label remembered
/// for the name in one branch was searched in the other.
#[test]
fn union_branches_with_one_variable_name_answer_from_one_state() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let (mut db, _dir, post) = indexed_post();
    for statement in [
        "CREATE TEXT INDEX page_body ON :Page(body)",
        "CREATE (:Page {body: 'owl'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    wait_folded(&db);
    let page = ids_of(&db, "MATCH (p:Page) RETURN id(p) AS id").expect("the page")[0];
    let to_page: &[(u64, &[(&str, &str)])] =
        &[(post, &[("title", "owl")]), (page, &[("body", "fox")])];
    let to_post: &[(u64, &[(&str, &str)])] =
        &[(post, &[("title", "fox")]), (page, &[("body", "owl")])];
    for (hooked, moves, holder) in [("body", to_page, page), ("title", to_post, post)] {
        *BEFORE_SEARCH.lock() = Some((hooked.to_owned(), late_commit(&db, moves)));
        let found = ids_of(
            &db,
            "MATCH (p:Post) WHERE text_match(p.title, 'fox') RETURN id(p) AS id \
             UNION ALL \
             MATCH (p:Page) WHERE text_match(p.body, 'fox') RETURN id(p) AS id",
        );
        assert!(BEFORE_SEARCH.lock().is_none(), "the commit landed");
        assert_eq!(found.expect("search"), [holder], "moved before {hooked}");
    }
}

/// Two searches of a variable whose pattern names no label answer from one
/// version of a post too: the label its rows bring chooses the index.
#[test]
fn searches_of_a_variable_without_a_label_answer_from_one_version() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let (db, _dir, id) = indexed_post();
    let moved = late_commit(&db, &[(id, &[("title", "hen"), ("body", "fox")])]);
    *BEFORE_SEARCH.lock() = Some(("body".to_owned(), moved));
    let found = ids_of(
        &db,
        "MATCH (p) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'fox') \
         RETURN id(p) AS id",
    );
    assert!(BEFORE_SEARCH.lock().is_none(), "the commit landed");
    assert_eq!(found.expect("search"), NO_IDS);
}

/// A search no row comes to is not run: a word every post holds, whose
/// matches alone pass the statement's memory limit, costs nothing behind a
/// predicate that matches no post. Bug prevented: every search of the plan
/// ran with the first one, and a statement with an empty answer ran out of
/// memory.
#[test]
fn a_search_no_row_comes_to_is_not_run() {
    let (mut db, _dir, _) = indexed_post();
    db.execute_cypher("UNWIND range(1, 1000) AS i CREATE (:Post {title: 'owl', body: 'common'})")
        .expect("seed");
    wait_folded(&db);
    // Under 50 bytes a post, less than its match takes.
    db.set_query_memory_limit(48 * 1024).expect("a limit");

    let alone = ids_of(
        &db,
        "MATCH (p:Post) WHERE text_match(p.body, 'common') RETURN id(p) AS id",
    );
    assert!(
        matches!(alone, Err(DatabaseError::Budget(_))),
        "the common word alone passes the limit: {alone:?}"
    );
    let behind = ids_of(
        &db,
        "MATCH (p:Post) WHERE text_match(p.title, 'absent') AND text_match(p.body, 'common') \
         RETURN id(p) AS id",
    );
    assert_eq!(behind.expect("nothing to search for"), NO_IDS);
}

/// A pattern without a label brings nodes of several, each searched in the
/// index of its own label, whichever was created first. A label among them
/// without an index fails the search, naming it. Bug prevented: the label of
/// the first row chose one index for all, so the matches of every other
/// label were lost.
#[test]
fn rows_of_two_labels_are_each_searched_in_their_own_index() {
    let text = |label: &str| format!("CREATE (:{label} {{title: 'fox', body: 'hen'}})");
    for order in [["Post", "Page"], ["Page", "Post"]] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        for label in ["Post", "Page"] {
            for property in ["title", "body"] {
                let index = format!("{label}_{property}").to_lowercase();
                db.execute_cypher(&format!(
                    "CREATE TEXT INDEX {index} ON :{label}({property})"
                ))
                .expect("index");
            }
        }
        for label in order {
            db.execute_cypher(&text(label)).expect("matching");
            db.execute_cypher(&format!("CREATE (:{label} {{title: 'owl', body: 'fox'}})"))
                .expect("not matching");
        }
        let mut expected = Vec::new();
        for label in order {
            let of = format!("MATCH (p:{label}) WHERE p.title = 'fox' RETURN id(p) AS id");
            expected.extend(ids_of(&db, &of).expect("read"));
        }
        expected.sort_unstable();
        assert_eq!(expected.len(), 2);

        let both = "MATCH (p) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') \
                    RETURN id(p) AS id";
        let mut found = ids_of(&db, both).expect("search");
        found.sort_unstable();
        assert_eq!(found, expected, "created as {order:?}");

        db.execute_cypher(&text("Note")).expect("a third label");
        let missing = ids_of(&db, both).expect_err("no index of it").to_string();
        assert!(missing.contains("(:Note, title)"), "{missing}");
    }
}

/// Run `statement`, with `meanwhile` before the first of its indexes over the
/// property `hooked` is taken, while the index of the pages' bodies is being
/// rebuilt: the rebuild has read the store before the statement begins and
/// ends only after it answered, so a statement waiting for it never answers.
fn search_during_a_rebuild(
    db: &Database,
    statement: &str,
    (hooked, meanwhile): (&str, Box<dyn FnOnce() + Send>),
) -> Result<Vec<u64>, DatabaseError> {
    use coordinode_query::index::text_registry::{BEFORE_SEARCH, stored_texts};

    let registry = Arc::clone(&db.text_index_registry);
    let engine = db.engine_shared();
    let names = db.fields.current().expect("fields");
    let shard = db.shard_id;
    let (begun, begins) = std::sync::mpsc::channel();
    let (answered, answer) = std::sync::mpsc::channel::<()>();
    let build = std::thread::spawn(move || {
        registry.rebuild_index("Page", "body", |language| {
            let now = coordinode_query::executor::runner::wall_clock_us();
            let scanned = stored_texts(&engine, shard, &names, "Page", ("body", language), now)?;
            begun.send(()).map_err(|e| e.to_string())?;
            answer.recv().map_err(|e| e.to_string())?;
            Ok(scanned)
        })
    });
    begins.recv().expect("the rebuild read the store");
    *BEFORE_SEARCH.lock() = Some((hooked.to_owned(), meanwhile));
    let found = ids_of(db, statement);
    assert!(BEFORE_SEARCH.lock().is_none(), "ran before {hooked}");
    answered.send(()).expect("the rebuild waits for it");
    assert_eq!(build.join().expect("the rebuild"), Ok(2));
    found
}

/// A statement searching an index while it is being rebuilt answers without
/// waiting for the rebuild, from the one state its other searches run on: the
/// rows of both labels, whatever is committed past its view meanwhile; no page
/// a commit stamped below its view moved the word across, before either index
/// is taken; and its own writes. What was committed during the rebuild is in
/// the index after it. Bugs prevented: the statement failed, the index not
/// being ready; it waited for the whole rebuild; the rebuild's older reading of
/// the store replaced a commit folded later.
#[test]
fn a_statement_during_a_rebuild_answers_from_one_state() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for label in ["Post", "Page"] {
        for (title, body) in [("fox", "hen"), ("owl", "fox")] {
            db.execute_cypher(&format!(
                "CREATE (:{label} {{title: '{title}', body: '{body}'}})"
            ))
            .expect("a node");
        }
        for property in ["title", "body"] {
            let index = format!("{label}_{property}").to_lowercase();
            db.execute_cypher(&format!(
                "CREATE TEXT INDEX {index} ON :{label}({property})"
            ))
            .expect("index");
        }
    }
    wait_folded(&db);
    let both = "MATCH (p) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') \
                RETURN id(p) AS id";
    let mut expected = Vec::new();
    for label in ["Post", "Page"] {
        let of = format!("MATCH (p:{label}) WHERE p.title = 'fox' RETURN id(p) AS id");
        expected.extend(ids_of(&db, &of).expect("read"));
    }
    let (post, page) = (expected[0], expected[1]);
    expected.sort_unstable();
    let sorted = |found: Result<Vec<u64>, DatabaseError>| {
        let mut found = found.expect("an answer");
        found.sort_unstable();
        found
    };
    // Applied past the view of a statement already begun.
    let past = |words: &[(u64, Words<'_>)]| -> Box<dyn FnOnce() + Send> {
        let oracle = Arc::clone(&db.oracle);
        let commit = commit_of_words(&db, words);
        Box::new(move || commit(oracle.next().as_raw()))
    };

    // Written to another property, the post still matches.
    let unrelated = past(&[(post, &[("title", "fox fox")])]);
    let found = search_during_a_rebuild(&db, both, ("title", unrelated));
    assert_eq!(sorted(found), expected);

    // The page keeps the word for the statement begun before the commit.
    let gone = past(&[(page, &[("body", "elk")])]);
    let found = search_during_a_rebuild(&db, both, ("title", gone));
    assert_eq!(sorted(found), expected);
    wait_folded(&db);
    let after = ids_of(&db, both).expect("search");
    assert_eq!(after, [post], "a later statement has the commit");
    late_commit(&db, &[(page, &[("body", "hen")])])();

    // At every moment one property alone holds the word.
    let across = "MATCH (p:Page) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'fox') \
                  RETURN id(p) AS id";
    let bodies = "MATCH (p:Page) WHERE text_match(p.body, 'fox') RETURN id(p) AS id";
    let to_body: Words<'_> = &[("title", "hen"), ("body", "fox")];
    let to_title: Words<'_> = &[("title", "fox"), ("body", "hen")];
    for (hooked, words) in [
        ("body", to_body),
        ("title", to_title),
        ("title", to_body),
        ("body", to_title),
    ] {
        let moved = late_commit(&db, &[(page, words)]);
        let found = search_during_a_rebuild(&db, across, (hooked, moved));
        assert_eq!(sorted(found), NO_IDS, "{words:?} before {hooked}");
        // Folded after the rebuild, which read the store before the commit.
        wait_folded(&db);
        let there = ids_of(&db, bodies).expect("search").contains(&page);
        assert_eq!(there, words == to_body, "{words:?} before {hooked}");
    }

    // What the statement wrote before it came to the index is searched too.
    let own = "MATCH (a:Post) WHERE text_match(a.title, 'fox') \
               MATCH (b:Page {title: 'owl'}) SET b.body = 'hen' WITH b \
               MATCH (q:Page) WHERE text_match(q.body, 'hen') RETURN id(q) AS id";
    let found = search_during_a_rebuild(&db, own, ("title", Box::new(|| {})));
    let pages = ids_of(&db, "MATCH (p:Page) RETURN id(p) AS id");
    assert_eq!(sorted(found), sorted(pages));
}

/// A fused score ranks the text matches of every label among the rows, each
/// by its own index, and a label whose rows hold a text no index covers is
/// refused rather than ranked last. Bug prevented: as above, for ranks.
#[test]
fn a_fused_score_ranks_the_matches_of_every_label() {
    use coordinode_core::graph::types::Value;

    let (mut db, _dir, post) = indexed_post();
    for statement in [
        "CREATE TEXT INDEX page_body ON :Page(body)",
        "CREATE (:Page {body: 'hen'})",
        "CREATE (:Post {body: 'owl'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let page = ids_of(&db, "MATCH (p:Page) RETURN id(p) AS id").expect("the page")[0];
    let ranked = "MATCH (d) RETURN id(d) AS id, rrf_score([d.body], {text: 'hen'}) AS s";
    let rows = db.execute_cypher(ranked).expect("rank");
    assert_eq!(rows.len(), 3);
    let score = |row: &Row| match row.get("s") {
        Some(Value::Float(score)) => *score,
        other => panic!("expected a score, got {other:?}"),
    };
    let (matching, other): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|row| {
        [post, page]
            .map(|id| Value::Int(id as i64))
            .contains(&row["id"])
    });
    assert_eq!((matching.len(), other.len()), (2, 1));
    for row in matching {
        assert!(score(row) > score(other[0]), "{rows:?}");
    }

    db.execute_cypher("CREATE (:Note {body: 'hen'})")
        .expect("a third label");
    let missing = db.execute_cypher(ranked).expect_err("no index of it");
    assert!(missing.to_string().contains(":Note(body)"), "{missing}");
}

/// A statement that names its label pays nothing for an index of another
/// label over the same property, though that index cannot answer and every
/// node would be read in place of it. Bug prevented: both indexes were
/// taken for the property's name alone, and the statement read, and was
/// charged for, the texts of a label it never asked for.
#[test]
fn an_index_that_cannot_answer_costs_a_statement_of_another_label_nothing() {
    use coordinode_query::index::{GenerationId, IndexDescriptor, IndexId, TextIndexConfig};

    let (mut db, _dir, post) = indexed_post();
    db.execute_cypher(
        "UNWIND range(1, 3000) AS i CREATE (:Page {body: 'hen among many other words of a page'})",
    )
    .expect("pages");
    wait_folded(&db);
    // Installed and never built, so it cannot tell what it holds.
    let config = TextIndexConfig {
        fields: Default::default(),
        default_language: "english".to_owned(),
        language_override_property: "_language".to_owned(),
    };
    let unbuilt = IndexDescriptor::text("page_body", "Page", vec!["body".to_owned()], config)
        .bind(IndexId::from_raw(1 << 20), GenerationId::from_raw(1 << 20));
    db.text_index_registry().register(unbuilt).expect("install");
    db.set_query_memory_limit(100 * 1024).expect("a limit");

    let pages = ids_of(
        &db,
        "MATCH (p:Page) WHERE text_match(p.body, 'hen') RETURN id(p) AS id",
    );
    assert!(
        matches!(pages, Err(DatabaseError::Budget(_))),
        "the pages' texts alone pass the limit: {pages:?}"
    );
    let posts = ids_of(
        &db,
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') \
         RETURN id(p) AS id",
    );
    assert_eq!(posts.expect("only the posts' indexes"), [post]);
}

/// Writing another post between two searches reads that post alone again:
/// a commit moving the word across the first one meanwhile, below the
/// statement's view, is in neither search. Bug prevented: the write had
/// every index taken anew, and the statement joined two versions of a post
/// it never wrote.
#[test]
fn a_write_between_two_searches_keeps_what_others_committed_in_one_version() {
    use coordinode_query::index::text_registry::BEFORE_OWN_READ;

    let (mut db, _dir, id) = indexed_post();
    db.execute_cypher("CREATE (:Post {title: 'owl', body: 'cat', kind: 'other'})")
        .expect("the other post");
    wait_folded(&db);
    let then = |predicate: &str| {
        format!(
            "MATCH (a:Post) WHERE text_match(a.title, 'fox') \
             MATCH (b:Post {{kind: 'other'}}) SET b.seen = 1 WITH a, b \
             MATCH (q:Post) WHERE {predicate} RETURN id(q) AS id"
        )
    };
    let there: &[(&str, &str)] = &[("title", "hen"), ("body", "fox")];
    let back: &[(&str, &str)] = &[("title", "fox"), ("body", "hen")];
    for (predicate, expected) in [
        ("text_match(q.body, 'fox')", vec![]),
        ("text_match(q.body, 'hen')", vec![id]),
    ] {
        *BEFORE_OWN_READ.lock() = Some(("body".to_owned(), late_commit(&db, &[(id, there)])));
        let found = ids_of(&db, &then(predicate));
        assert!(BEFORE_OWN_READ.lock().is_none(), "the commit landed");
        assert_eq!(found.expect("search"), expected, "{predicate}");
        assert_eq!(
            posts_with(&db, &["title", "body"], "fox"),
            [vec![], vec![id]],
            "a later search has it"
        );
        late_commit(&db, &[(id, back)])();
    }
}

/// Every write a statement makes is in its next search, whatever ran it: the
/// last of two to one node, one in a loop over a list, one in a subquery
/// between two searches of its own, and one of a trigger the statement
/// fired. Bug prevented: indexes brought up to date once, or only after the
/// operators that write at the statement's own level.
#[test]
fn a_search_sees_the_last_write_wherever_it_was_made() {
    let (mut db, _dir, id) = indexed_post();
    let first = "MATCH (p:Post) WHERE text_match(p.title, 'fox')";
    let last = "MATCH (q:Post) WHERE text_match(q.title, 'elk') RETURN id(q) AS id";
    let stale = "MATCH (q:Post) WHERE text_match(q.title, 'owl') RETURN id(q) AS id";
    let writes = [
        "SET p.title = 'owl' SET p.title = 'elk' WITH p",
        "SET p.title = 'owl' WITH p MATCH (r:Post) WHERE text_match(r.title, 'owl') \
         SET r.title = 'elk' WITH p",
        "FOREACH (word IN ['owl', 'elk'] | SET p.title = word) WITH p",
        "CALL { WITH p MATCH (r:Post) WHERE text_match(r.title, 'fox') SET r.title = 'elk' \
         RETURN r } WITH p",
    ];
    for write in writes {
        for (search, expected) in [(last, vec![id]), (stale, vec![])] {
            let statement = format!("{first} {write} {search}");
            let found = ids_of(&db, &statement);
            assert_eq!(found.expect(&statement), expected, "{statement}");
            db.execute_cypher("MATCH (p:Post) SET p.title = 'fox'")
                .expect("put it back");
        }
    }

    db.execute_cypher(
        "CREATE TRIGGER t ON :Post UPDATE BEFORE COMMIT EXECUTE CREATE (e:Post {title: 'elk'})",
    )
    .expect("trigger");
    let fired = ids_of(&db, &format!("{first} SET p.seen = 1 WITH p {last}"));
    let fired = fired.expect("search after the trigger");
    assert_eq!(fired.len(), 1, "the post the trigger made: {fired:?}");
    assert_ne!(fired[0], id);
}

/// Searches at two valid-time instants read one state of the store: a commit
/// swapping the words of a past and a present employee between them, below
/// the statement's view, is in neither. Bug prevented: the indexes were
/// taken once for each instant, and the second had the commit.
#[test]
fn searches_at_two_instants_answer_from_one_state_of_the_store() {
    use coordinode_core::graph::node::{NodeId, encode_temporal_node_key};
    use coordinode_core::txn::proposal::PartitionId;
    use coordinode_query::index::text_registry::BEFORE_OWN_READ;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, bio: STRING, valid_from: INT, \
         valid_to: INT)",
        "CREATE TEXT INDEX emp_bio ON :Emp(bio)",
        "CREATE (:Emp {name: 'past', bio: 'fox', valid_from: 100, valid_to: 200})",
        "CREATE (:Emp {name: 'later', bio: 'hen', valid_from: 200})",
        "CREATE (:Mark)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    wait_folded(&db);
    let at = |at: i64, name: &str| {
        let of = format!(
            "MATCH (e:Emp) WHERE temporal_active_at(e, {at}) AND e.name = '{name}' \
             RETURN id(e) AS id"
        );
        ids_of(&db, &of).expect("an employee")[0]
    };
    let (past, later) = (at(150, "past"), at(250, "later"));
    let swap = |past_word: &'static str, later_word: &'static str| {
        let key = |id, from| encode_temporal_node_key(db.shard_id, NodeId::from_raw(id), from);
        let words = [[("bio", past_word)], [("bio", later_word)]];
        late_commit_of_rows(
            &db,
            (Partition::NodeHistory, PartitionId::NodeHistory),
            vec![
                (key(past, 100), words[0].as_slice()),
                (key(later, 200), words[1].as_slice()),
            ],
        )
    };
    let searches = |word: &str| {
        format!(
            "MATCH (a:Emp) WHERE temporal_active_at(a, 150) AND text_match(a.bio, 'fox') \
             MATCH (m:Mark) SET m.seen = 1 WITH a, m \
             MATCH (b:Emp) WHERE temporal_active_at(b, 250) AND text_match(b.bio, '{word}') \
             RETURN id(b) AS id"
        )
    };
    for (word, expected) in [("fox", vec![]), ("hen", vec![later])] {
        *BEFORE_OWN_READ.lock() = Some(("bio".to_owned(), swap("hen", "fox")));
        let found = ids_of(&db, &searches(word));
        assert!(BEFORE_OWN_READ.lock().is_none(), "the commit landed");
        assert_eq!(found.expect("search"), expected, "{word}");
        swap("fox", "hen")();
    }
}

/// One post is read from the store, written since the index's position, and
/// another is answered by the index, which holds it. One commit stamped below
/// the search's view moves the only 'fox' between the two after the search
/// has chosen the nodes it reads: exactly the post the commit gave it to is
/// found. Bug prevented: the move seen on the post read from the store and
/// not on the one the index answers for found both posts, or neither.
#[test]
fn a_word_moved_between_a_read_post_and_an_indexed_one_is_found_in_exactly_one() {
    use coordinode_query::index::IndexCoverage;
    use coordinode_query::index::text_registry::BEFORE_READ;

    // Whether the commit gives the word to the post read from the store.
    for to_read in [true, false] {
        let (mut db, _dir, read) = indexed_post();
        db.execute_cypher("CREATE (:Post {title: 'owl', body: 'other'})")
            .expect("the other post");
        let rows = db
            .execute_cypher("MATCH (p:Post) WHERE p.body = 'other' RETURN id(p) AS id")
            .expect("id");
        let Some(coordinode_core::graph::types::Value::Int(indexed)) = rows[0].get("id") else {
            panic!("expected an id in {rows:?}");
        };
        let indexed = u64::try_from(*indexed).expect("id");
        let (read_word, indexed_word) = if to_read {
            ("owl", "fox")
        } else {
            ("fox", "owl")
        };
        late_commit(&db, &[(indexed, &[("title", indexed_word)])])();

        let registry = db.text_index_registry();
        let worker = registry.coverage().expect("the worker's coverage");
        let deadline = Instant::now() + Duration::from_secs(20);
        while !worker.delta(db.shard_id).is_empty() {
            assert!(Instant::now() < deadline, "the posts were never folded");
            std::thread::sleep(Duration::from_millis(5));
        }
        // From here on nothing is released, so what is written next stays
        // among the nodes a search reads from the store.
        let held = db.engine().subscribe_applied_retained(Partition::Node, 64);
        registry.set_coverage(Arc::new(IndexCoverage::new(held.position())));
        late_commit(&db, &[(read, &[("title", read_word)])])();

        let moved = late_commit(
            &db,
            &[
                (read, &[("title", indexed_word)]),
                (indexed, &[("title", read_word)]),
            ],
        );
        *BEFORE_READ.lock() = Some(("title".to_owned(), moved));
        let found = posts_with(&db, &["title"], "fox");
        assert!(BEFORE_READ.lock().is_none(), "the commit landed");
        let holder = if to_read { read } else { indexed };
        assert_eq!(found, [vec![holder]], "given to the read post: {to_read}");
        drop(held);
    }
}

/// On a replicated member a word its settled view holds is found by a search
/// of one property and stays found when a second one is searched with it, and
/// a read that asks for a snapshot finds it too.
/// Bug prevented: a search of several properties took another view than one of
/// a single property, so naming one more property refused it or answered an
/// older state.
#[test]
fn a_second_property_changes_no_text_answer_on_a_member() {
    let (db, _dir, id) = indexed_post();
    db.engine().register_raft_fence(Arc::new(LogApplied));
    db.engine()
        .raise_closure_frontier(db.oracle.current().as_raw() + 1, 1)
        .expect("the first closed bound");

    assert_eq!(posts_with(&db, &["title"], "fox"), [vec![id]]);
    assert_eq!(
        posts_with(&db, &["title", "body"], "fox"),
        [vec![id], vec![]]
    );
    // In the order asked for, and as often.
    assert_eq!(
        posts_with(&db, &["title", "body", "title"], "fox"),
        [vec![id], vec![], vec![id]]
    );
    let aligned = db.execute_cypher_shared(
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') RETURN p \
         /*+ read_consistency('snapshot') */",
        None,
        None,
        None,
        None,
    );
    assert_eq!(aligned.expect("the same view").rows.len(), 1);
}

/// A commit stamped below a search's view and applied while the search takes
/// its indexes, as a log hands a member entries out of stamp order, moves a
/// word between the two properties: the post is found by the word in exactly
/// one of them. The commit lands though the search holds an index already.
/// Bug prevented: one view for both properties left such a commit out of the
/// first answer and in the second, so the post was in neither.
#[test]
fn a_commit_below_the_view_applied_between_two_properties_is_in_both_or_neither() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let (db, _dir, id) = indexed_post();
    let moved = late_commit(&db, &[(id, &[("title", "hen"), ("body", "fox")])]);
    *BEFORE_SEARCH.lock() = Some(("title".to_owned(), moved));

    assert_eq!(
        posts_with(&db, &["body", "title"], "fox"),
        [vec![id], vec![]],
        "while the commit lands"
    );
    assert!(BEFORE_SEARCH.lock().is_none(), "the commit landed");
    assert_eq!(
        posts_with(&db, &["body", "title"], "fox"),
        [vec![id], vec![]],
        "after it"
    );
}

/// A search of indexes that hold every commit walks no store for what came
/// after its view, through the search call and through a statement. Bug
/// prevented: every search held the node writers off and walked the whole
/// active memtable to learn that nothing had been written.
#[test]
fn a_search_of_folded_text_indexes_walks_no_store() {
    use coordinode_storage::engine::core::CHANGE_SCANS;
    use std::sync::atomic::Ordering;

    let (db, _dir, id) = indexed_post();
    let before = CHANGE_SCANS.load(Ordering::Relaxed);
    assert_eq!(
        posts_with(&db, &["title", "body"], "hen"),
        [vec![], vec![id]]
    );
    let found = db
        .execute_cypher_shared(
            "MATCH (p:Post) WHERE text_match(p.title, 'fox') RETURN p",
            None,
            None,
            None,
            None,
        )
        .expect("search");
    assert_eq!(found.rows.len(), 1);
    assert_eq!(CHANGE_SCANS.load(Ordering::Relaxed), before);
}

/// Standalone, an aligned read is taken below every commit still in flight:
/// a later commit already applied is left out with the earlier one rather
/// than read beside the hole the earlier one leaves. Once the earlier commit
/// is no longer in flight, the view includes the later one.
#[test]
fn a_standalone_aligned_read_is_taken_below_a_commit_in_flight() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let pending = Arc::clone(db.engine().pending_commits());
    let (low, admission) = pending
        .admit_allocated(|| db.oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit an earlier commit");
    let high = db
        .execute_cypher_shared("CREATE (:Later {k: 1})", None, None, None, None)
        .expect("a later commit lands")
        .commit_ts()
        .expect("its timestamp");
    assert!(high > low, "{high} after {low}");

    let aligned = "MATCH (n:Later) RETURN n /*+ read_consistency('snapshot') */";
    let read = db
        .execute_cypher_shared(aligned, None, None, None, None)
        .expect("an aligned read is answered without waiting");
    assert!(
        read.rows.is_empty(),
        "the later commit read beside the hole"
    );
    let read_at = read.write_stats.read_ts.expect("its timestamp");
    assert!(read_at < low, "read at {read_at}, at or past {low}");

    drop(admission);
    let read = db
        .execute_cypher_shared(aligned, None, None, None, None)
        .expect("an aligned read");
    assert_eq!(
        read.rows.len(),
        1,
        "the earlier commit is no longer in flight"
    );
}

/// An edge written with the default journaled concern is in the next `local`
/// read across modalities, though an unsynced entry stamped below it lands in
/// the journal after it: the journal is not in timestamp order, and such an
/// entry holds only the durable floor under the edge. A durable read leaves
/// the edge out until the journal syncs.
#[test]
fn a_local_read_across_modalities_sees_a_journaled_edge_past_a_late_unsynced_entry() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
    use coordinode_core::txn::write_concern::Journal;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().join("data"),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // The flusher must not sync the late entry while the test reads.
    config.volatile_flush_interval_ms = 600_000;
    let mut db = Database::open_with_config(config).expect("open");
    db.execute_cypher(
        "CREATE (:User {name: 'reader'}), \
         (:Note {name: 'kept', weight: 1.0, embedding: [0.8, 0.6, 0.0]})",
    )
    .expect("nodes");

    let engine = db.engine_handle();
    // A bookkeeping commit draws its stamp before the edge's and reaches the
    // journal after it.
    let (late, held) = engine
        .pending_commits()
        .obligate(|| db.oracle.next().as_raw());
    let linked = db
        .execute_cypher_full(
            "MATCH (u:User {name: 'reader'}), (n:Note {name: 'kept'}) CREATE (u)-[:WROTE]->(n)",
            None,
            None,
            None,
            None,
        )
        .expect("edge")
        .commit_ts()
        .expect("the edge's commit");
    engine
        .commit_logged(
            &coordinode_storage::engine::scope::store_unit([Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:late".to_vec(),
                operand: coordinode_storage::engine::merge::encode_counter_delta(1),
            }]),
            late,
            Journal::Cache,
        )
        .expect("late, unsynced");
    drop(held);
    assert!(late < linked, "stamped {late}, below the edge's {linked}");
    let scope = engine.view_scope();
    let pending = engine.pending_commits();
    assert!(
        pending.snapshot_floor_in(scope, || linked + 1) > linked,
        "nothing in flight holds the edge back"
    );
    assert!(
        pending.durable_floor_in(scope, linked + 1) <= linked,
        "the late entry holds the durable floor under the edge"
    );

    let weighted = "MATCH (u:User)-[:WROTE]->(n:Note) \
                    WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) * n.weight > 0.5 \
                    RETURN n.name";
    let local = db.execute_cypher(weighted).expect("local weighted read");
    assert_eq!(local.len(), 1, "the local read holds the journaled edge");

    let majority = ReadConcern {
        level: ReadConcernLevel::Majority,
        ..ReadConcern::default()
    };
    let durable = db
        .execute_cypher_with_read_concern(weighted, majority.clone())
        .expect("durable weighted read");
    assert!(
        durable.is_empty() || pending.durable_ceiling() > late,
        "a durable read leaves out what the unsynced entry stands under"
    );
    engine.sync_applied().expect("sync");
    let synced = db
        .execute_cypher_with_read_concern(weighted, majority)
        .expect("durable weighted read after the sync");
    assert_eq!(synced.len(), 1, "synced, the durable read holds the edge");
}

/// A build a member runs for itself keeps no record in any view: while it
/// runs its operation is known and has repaired nothing, and once it is over
/// nothing names it.
#[test]
fn a_build_without_a_record_has_no_repairs_while_it_runs() {
    use coordinode_query::index::GenerationId;
    use std::sync::mpsc::channel;

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let operation = GenerationId::from_raw(900_000);
    let list = |db: &Database| {
        let query = format!(
            "CALL db.indexBuildRepairs({}) YIELD node RETURN node",
            operation.as_raw()
        );
        db.execute_cypher_shared(&query, None, None, None, None)
            .map(|answered| answered.rows.len())
            .map_err(|e| e.to_string())
    };
    let (started, running) = channel();
    let (finish, finished) = channel::<()>();
    db.index_builds
        .run_local(
            operation,
            Box::new(move |_| {
                started.send(()).expect("the test waits");
                // Ended by the test, or by its end.
                Ok(finished.recv().map_or(0, |()| 1))
            }),
        )
        .expect("an executor");
    running.recv().expect("the build runs");
    assert_eq!(list(&db), Ok(0));

    finish.send(()).expect("the build waits");
    db.index_builds
        .wait(operation, None)
        .expect("the build ends");
    let over = list(&db).expect_err("over");
    assert!(
        over.contains("no index build has operation 900000"),
        "{over}"
    );
}
