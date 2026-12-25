use super::*;
use coordinode_core::txn::write_concern::WriteConcern;

fn standalone(defaults: AdmissionDefaults) -> (Admitter, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Database::open(dir.path()).expect("open database");
    (
        Admitter::new(Arc::new(RwLock::new(database))).with_defaults(defaults),
        dir,
    )
}

/// What `call` answers when first polled, `None` when it waits for anything.
async fn answered_at_once<T>(call: impl Future<Output = T>) -> Option<T> {
    let mut call = std::pin::pin!(call);
    std::future::poll_fn(|cx| {
        std::task::Poll::Ready(match call.as_mut().poll(cx) {
            std::task::Poll::Ready(answer) => Some(answer),
            std::task::Poll::Pending => None,
        })
    })
    .await
}

/// An immediate read checks its state at once, with or without a deadline,
/// and its end refuses as not ready rather than as the deadline.
#[test]
fn an_immediate_reads_wait_ends_now_as_not_ready() {
    let deadline = Instant::now() + Duration::from_secs(5);
    for deadline in [None, Some(deadline)] {
        let now = WaitEnd::of(Readiness::Immediate, deadline)
            .expect("representable")
            .expect("a wait");
        assert_eq!(now.left(), Duration::ZERO);
        assert!(!now.cut, "an immediate read refuses as not ready");
    }
}

/// An ordinary read waits to the end of its statement, never to an
/// allowance of its own, and that end is the deadline's outcome, not not
/// ready. Without a time limit it waits on for as long as the clock can
/// count, which only the state arriving or a cancellation cuts short.
#[test]
fn an_ordinary_reads_wait_ends_at_its_statements_deadline() {
    let deadline = Instant::now() + Duration::from_secs(5);
    let bounded = WaitEnd::of(Readiness::Await, Some(deadline))
        .expect("finite")
        .expect("a wait");
    assert_eq!(bounded.at, deadline);
    assert!(bounded.cut, "the deadline ends an ordinary wait");

    let unlimited = WaitEnd::of(Readiness::Await, None)
        .expect("representable")
        .expect("a wait");
    assert!(unlimited.cut);
    assert!(
        unlimited.left() > Duration::from_secs(24 * 60 * 60),
        "no time limit waits on: {unlimited:?}"
    );

    // A past deadline leaves nothing to wait: the read ends at once, as the
    // deadline.
    let passed = Instant::now();
    let ended = WaitEnd::of(Readiness::Await, Some(passed))
        .expect("finite")
        .expect("a wait");
    assert_eq!(ended.left(), Duration::ZERO);
    assert!(ended.cut);
}

/// A fence step that would wait forever ends when its operation does: at its
/// deadline with the deadline's outcome, at its cancel with the cancel's,
/// and runs to its end when neither comes first.
#[tokio::test]
async fn a_fence_step_ends_with_its_operation() {
    let forever = std::future::pending::<()>;

    let started = Instant::now();
    let timed = within_deadline_and_cancel(
        Some(Instant::now() + Duration::from_millis(50)),
        None,
        forever(),
    )
    .await;
    assert!(
        matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "{timed:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(5));

    let cancel = CancelFlag::new();
    let thrower = {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            cancel.cancel();
        })
    };
    let cancelled = within_deadline_and_cancel(None, Some(&cancel), forever()).await;
    thrower.await.expect("thrower");
    assert!(
        matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{cancelled:?}"
    );

    let done = within_deadline_and_cancel(
        Some(Instant::now() + Duration::from_secs(60)),
        Some(&CancelFlag::new()),
        async { 7 },
    )
    .await;
    assert!(matches!(done, Ok(7)), "{done:?}");
}

/// The time a statement names by a parameter is known to its admission as one
/// written out is: from the value of each call, though the calls share one
/// kept plan, and through an expression over it. One given no value, or a
/// value that is no time, names none and is left for the run to refuse.
/// Bug prevented: a read by a parameter was admitted as one naming no time,
/// so a member that could not answer it kept it rather than send it on.
#[test]
fn a_time_given_as_a_parameter_is_named_at_admission() {
    let (admitter, _dir) = standalone(AdmissionDefaults::default());
    let named = |query: &str, value: Option<Value>| {
        admitter
            .check(
                Submitted::new(query, &|name| value.clone().filter(|_| name == "t")),
                &Requested::default(),
            )
            .expect("checked")
            .named_time
            .map(|at| at.ts)
    };
    let by_parameter = "MATCH (n:Kept) RETURN n AS OF TIMESTAMP $t";
    for at in [1_700_000_000_000_000_u64, 42] {
        let value = i64::try_from(at).expect("a time");
        assert_eq!(named(by_parameter, Some(Value::Int(value))), Some(at));
        assert_eq!(named(by_parameter, Some(Value::Timestamp(value))), Some(at));
        let written = format!("MATCH (n:Kept) RETURN n AS OF TIMESTAMP {at}");
        assert_eq!(named(&written, None), Some(at));
        assert_eq!(
            named(
                "MATCH (n:Kept) RETURN n AS OF TIMESTAMP $t - 2",
                Some(Value::Int(value))
            ),
            Some(at - 2)
        );
    }
    assert_eq!(
        named(
            by_parameter,
            Some(Value::String("1970-01-01T00:00:01Z".into()))
        ),
        Some(1_000_000)
    );
    for no_time in [
        None,
        Some(Value::Null),
        Some(Value::Int(-1)),
        Some(Value::String("noon".into())),
    ] {
        assert_eq!(named(by_parameter, no_time.clone()), None, "{no_time:?}");
    }
}

/// What a statement leaves out comes from the defaults, what it names wins,
/// and the write concern it leaves out stays unset for the database to fill.
#[test]
fn a_setting_left_out_is_the_default_and_a_named_one_wins() {
    let (admitter, _dir) = standalone(AdmissionDefaults {
        read_concern: ReadConcernLevel::Majority,
        read_preference: ReadPreference::Nearest,
    });

    let unnamed = admitter
        .check("RETURN 1", &Requested::default())
        .expect("checked");
    assert_eq!(unnamed.read_concern.level, ReadConcernLevel::Majority);
    assert_eq!(unnamed.read_preference, ReadPreference::Nearest);
    assert_eq!(unnamed.write_concern, None);

    let named = admitter
        .check(
            "RETURN 1",
            &Requested {
                read_concern: Some(ReadConcernLevel::Linearizable),
                read_preference: Some(ReadPreference::Primary),
                write_concern: Some(WriteConcern::majority()),
                ..Requested::default()
            },
        )
        .expect("checked");
    assert_eq!(named.read_concern.level, ReadConcernLevel::Linearizable);
    assert_eq!(named.read_preference, ReadPreference::Primary);
    assert_eq!(named.write_concern, Some(WriteConcern::majority()));
}

/// A combination that cannot be served is refused before anything waits or
/// runs, with the refusal that names the settings: a causal read at LOCAL or
/// LINEARIZABLE, a causal write under a concern that can be lost, a pinned
/// timestamp outside SNAPSHOT, a session SET with no session.
#[test]
fn an_unservable_combination_is_refused_before_it_runs() {
    let (admitter, _dir) = standalone(AdmissionDefaults::default());
    let causal = |level| Requested {
        read_concern: Some(level),
        after_ts: 1,
        ..Requested::default()
    };
    let by_position = |level| Requested {
        read_concern: Some(level),
        after_position: Some(coordinode_core::txn::read_concern::HistoryPosition {
            history: coordinode_core::txn::read_concern::HistoryId {
                deployment: coordinode_core::group::DeploymentId([1; 16]),
                group: coordinode_core::group::GroupId(0),
            },
            index: 1,
        }),
        ..Requested::default()
    };
    for level in [ReadConcernLevel::Local, ReadConcernLevel::Linearizable] {
        for requested in [causal(level), by_position(level)] {
            let refused = admitter
                .check("RETURN 1", &requested)
                .expect_err("a causal read needs MAJORITY or SNAPSHOT");
            assert!(
                matches!(refused, DatabaseError::SettingsRefused(_)),
                "{refused:?}"
            );
        }
    }

    let lossy_write = Requested {
        write_concern: Some(WriteConcern::w1()),
        ..causal(ReadConcernLevel::Majority)
    };
    let refused = admitter
        .check("CREATE (:Causal)", &lossy_write)
        .expect_err("a causal write must be majority-journaled");
    assert!(
        matches!(&refused, DatabaseError::SettingsRefused(m) if m.contains("writeConcern")),
        "{refused:?}"
    );
    // The same concern on a read is no concern of the causal check.
    admitter
        .check("RETURN 1", &lossy_write)
        .expect("a read under a weak write concern");

    let pinned = Requested {
        read_concern: Some(ReadConcernLevel::Majority),
        at_timestamp: 7,
        ..Requested::default()
    };
    let refused = admitter
        .check("RETURN 1", &pinned)
        .expect_err("a pinned timestamp needs SNAPSHOT");
    assert!(
        matches!(refused, DatabaseError::SettingsRefused(_)),
        "{refused:?}"
    );

    let refused = admitter
        .check("SET vector_consistency = 'exact'", &Requested::default())
        .expect_err("a session SET has no session here");
    assert!(
        matches!(refused, DatabaseError::SettingsRefused(_)),
        "{refused:?}"
    );
}

/// A statement the fence sends to the leader goes there once; with no leader
/// known it is refused naming none, the explicit no-leader answer, never a
/// role refusal a client would read as a misconfigured read; a statement
/// routed once is answered rather than routed again.
#[test]
fn a_role_refusal_names_the_leader_or_none() {
    let forward = fence_refusal(ReadFenceError::NotLeader, Some(2), false);
    assert!(matches!(forward, Ok(Admission::Forward(2))), "{forward:?}");

    let none = fence_refusal(ReadFenceError::NotLeader, None, false);
    assert!(
        matches!(none, Err(DatabaseError::NotLeader { leader_id: None })),
        "{none:?}"
    );
    let none = fence_refusal(ReadFenceError::LinearizableRequiresLeader, None, true);
    assert!(
        matches!(none, Err(DatabaseError::NotLeader { leader_id: None })),
        "{none:?}"
    );

    // Routed once already: answered with the refusal and the leader this
    // member knows, for the ingress to decide on, never routed on.
    let once = fence_refusal(ReadFenceError::NotLeader, Some(2), true);
    assert!(
        matches!(once, Err(DatabaseError::NotLeader { leader_id: Some(2) })),
        "{once:?}"
    );
    // A follower-only read on the leader is a role refusal whoever leads.
    let not_follower = fence_refusal(ReadFenceError::NotFollower, None, false);
    assert!(
        matches!(
            not_follower,
            Err(DatabaseError::ReadFence {
                kind: ReadFenceFailure::Role,
                ..
            })
        ),
        "{not_follower:?}"
    );
}

/// A standalone member runs every statement here unfenced, and a
/// transaction's commands too: there is no leader elsewhere.
#[tokio::test(flavor = "multi_thread")]
async fn a_standalone_member_runs_everything_here() {
    let (admitter, _dir) = standalone(AdmissionDefaults::default());
    assert!(!admitter.needs_fence());
    match admitter
        .admit("RETURN 1", &Requested::default(), false)
        .await
        .expect("admitted")
    {
        Admission::Run(admitted) => {
            assert_eq!(admitted.applied_index, 0);
            assert_eq!(admitted.history, None, "a standalone member has no log");
            assert!(!admitted.served_by_leader);
        }
        Admission::Forward(to) | Admission::ForwardRead(ReadForward { to, .. }) => {
            panic!("a standalone member forwarded to {to}")
        }
    }
    assert_eq!(admitter.transaction_leader().expect("no election"), None);
    assert!(matches!(
        admitter.router(2),
        Err(DatabaseError::PeerUnreachable { member: 2, .. })
    ));
}

/// An admitter bound to the namespace a session named waits for a causal
/// bound as a read of that namespace: a commit in flight confined to another
/// namespace neither holds a read nor a transaction start there, while one in
/// the session's own namespace does, and the admitter of the deployment's
/// default namespace is not held by it.
#[tokio::test(flavor = "multi_thread")]
async fn a_bound_admitter_waits_for_its_own_namespaces_commits_only() {
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner};
    use coordinode_storage::engine::scope::TreeId;

    let (admitter, _dir) = standalone(AdmissionDefaults::default());
    // Created through the storage engine, which every build has, with the
    // ids it gives back.
    let engine = admitter.database().expect("serving").read().engine_shared();
    let session_id = engine
        .create_namespace("session")
        .expect("create the session's namespace");
    let other_id = engine
        .create_namespace("other")
        .expect("create the other namespace");
    let binding = admitter.bind_namespace("session").expect("the session's");
    let session = Arc::clone(binding.database());
    let bound = admitter.in_namespace(binding);
    let hold = |namespace| {
        engine
            .pending_commits()
            .admit(
                || engine.oracle().expect("an oracle").next().as_raw(),
                vec![(
                    TreeId::namespace(namespace, Partition::Node),
                    b"held".to_vec(),
                )],
                Vec::new(),
                (
                    EffectOwner::Namespace(namespace),
                    coordinode_storage::engine::pending::Footprint::Unknown,
                ),
                AdmissionWait::Refuse,
                None,
            )
            .expect("a commit held in flight")
    };
    let commit = || {
        session
            .read()
            .execute_cypher_shared("CREATE (:Own)", None, None, None, None)
            .expect("the session's commit")
            .write_stats
            .commit_ts
            .expect("its commit time")
    };
    let immediate = |after_ts| Requested {
        read_concern: Some(ReadConcernLevel::Majority),
        after_ts,
        readiness: Readiness::Immediate,
        ..Requested::default()
    };
    let read = "MATCH (n:Own) RETURN n";

    let (foreign, foreign_held) = hold(other_id);
    let written = commit();
    assert!(written > foreign, "{written} is stamped above {foreign}");
    let admitted = bound.admit(read, &immediate(written), false).await;
    assert!(
        matches!(admitted, Ok(Admission::Run(_))),
        "another namespace's commit holds the session's read: {admitted:?}"
    );
    let started = bound
        .await_start_bound(
            Some(written),
            Some(ReadConcernLevel::Majority),
            Readiness::Immediate,
            None,
            None,
        )
        .await;
    assert!(
        started.is_ok(),
        "another namespace's commit holds the session's start: {started:?}"
    );

    let (own, own_held) = hold(session_id);
    let later = commit();
    assert!(later > own, "{later} is stamped above {own}");
    let request = immediate(later);
    let refused = answered_at_once(bound.admit(read, &request, false)).await;
    assert!(
        matches!(&refused, Some(Err(DatabaseError::ReadNotReady { requested, .. })) if *requested == later),
        "the session's own commit in flight holds its read: {refused:?}"
    );
    let refused = answered_at_once(bound.await_start_bound(
        Some(later),
        Some(ReadConcernLevel::Majority),
        Readiness::Immediate,
        None,
        None,
    ))
    .await;
    assert!(
        matches!(&refused, Some(Err(DatabaseError::ReadNotReady { requested, .. })) if *requested == later),
        "the session's own commit in flight holds its start: {refused:?}"
    );
    // Cancelled already, either ends as cancelled, not as not ready.
    let cancel = CancelFlag::new();
    cancel.cancel();
    let request = Requested {
        cancel: Some(cancel.clone()),
        ..immediate(later)
    };
    let refused = answered_at_once(bound.admit(read, &request, false)).await;
    assert!(
        matches!(
            refused,
            Some(Err(DatabaseError::Budget(BudgetStop::Cancelled)))
        ),
        "a cancelled read: {refused:?}"
    );
    let refused = answered_at_once(bound.await_start_bound(
        Some(later),
        Some(ReadConcernLevel::Majority),
        Readiness::Immediate,
        None,
        Some(&cancel),
    ))
    .await;
    assert!(
        matches!(
            refused,
            Some(Err(DatabaseError::Budget(BudgetStop::Cancelled)))
        ),
        "a cancelled start: {refused:?}"
    );
    let unbound = admitter.admit(read, &immediate(later), false).await;
    assert!(
        matches!(unbound, Ok(Admission::Run(_))),
        "the default namespace's admitter waits for the session's commit: {unbound:?}"
    );
    drop((own_held, foreign_held));
}
