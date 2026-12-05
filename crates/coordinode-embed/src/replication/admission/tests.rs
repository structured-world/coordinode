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

/// A probe's wait ends once for all its stages: cut first at an earlier
/// deadline, so even an allowance no clock can end is a finite one under
/// it; without a deadline such an allowance is refused as a setting. Zero
/// ends now. A probe's own end refuses as not ready; a deadline that cut it
/// ends it as the deadline does.
#[test]
fn a_probes_wait_ends_once_within_its_deadline() {
    let refused = WaitEnd::of(Readiness::Probe(Duration::MAX), None);
    assert!(
        matches!(refused, Err(DatabaseError::SettingsRefused(_))),
        "{refused:?}"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    let cut = WaitEnd::of(Readiness::Probe(Duration::MAX), Some(deadline))
        .expect("finite under the deadline")
        .expect("a wait");
    assert!(cut.cut && cut.at <= deadline, "{cut:?}");
    let own = WaitEnd::of(Readiness::Probe(Duration::from_millis(10)), Some(deadline))
        .expect("finite")
        .expect("a wait");
    assert!(!own.cut && own.at < deadline, "{own:?}");
    let zero = WaitEnd::of(Readiness::IMMEDIATE, None)
        .expect("zero")
        .expect("a wait");
    assert_eq!(zero.left(), Duration::ZERO);
    assert!(!zero.cut, "a probe at once refuses as not ready");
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

/// A read handed to another member keeps what it was: an ordinary read stays
/// ordinary, its deadline travelling with it; a probe carries what is left
/// of its allowance, never a fresh one.
#[test]
fn a_forwarded_read_keeps_its_readiness_and_whats_left_of_a_probe() {
    assert_eq!(remaining(Readiness::Await, None), Readiness::Await);
    let deadline = Instant::now() + Duration::from_secs(5);
    let ordinary = WaitEnd::of(Readiness::Await, Some(deadline)).expect("finite");
    assert_eq!(remaining(Readiness::Await, ordinary), Readiness::Await);

    let probe = Readiness::Probe(Duration::from_secs(60));
    let waited = WaitEnd::of(probe, Some(deadline)).expect("finite");
    let Readiness::Probe(left) = remaining(probe, waited) else {
        panic!("a probe stays a probe");
    };
    assert!(
        left <= Duration::from_secs(5),
        "cut at the deadline: {left:?}"
    );
}

/// A causal read on a standalone store refuses a wait the clock cannot
/// end before it waits, through the admitter's async path as well.
#[tokio::test]
async fn a_standalone_causal_wait_the_clock_cannot_end_is_refused() {
    let (admitter, _dir) = standalone(AdmissionDefaults::default());
    let refused = admitter
        .await_start_bound(Some(1), Readiness::Probe(Duration::MAX), None, None)
        .await;
    assert!(
        matches!(refused, Err(DatabaseError::SettingsRefused(_))),
        "{refused:?}"
    );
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
