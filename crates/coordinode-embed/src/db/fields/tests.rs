use super::*;

/// A registration refused because this member does not lead, or stopped
/// leading while it waited, leaves the statement that needed the names
/// refused as on a member that does not lead, so the host knows it ran
/// nothing and may send it again, instead of an untyped failure.
#[test]
fn a_registration_off_the_leader_refuses_the_statement_as_not_leader() {
    assert_eq!(
        registration_refusal(ProposalError::NotLeader { leader_id: Some(2) }),
        DictionaryError::NotLeader { leader_id: Some(2) }
    );
    for lost in [
        ProposalError::NotLeader { leader_id: None },
        ProposalError::LeadershipLost { term: 4 },
        ProposalError::ShuttingDown,
    ] {
        assert_eq!(
            registration_refusal(lost.clone()),
            DictionaryError::NotLeader { leader_id: None },
            "{lost:?}"
        );
    }
    // Any other failure stays a failed registration.
    assert!(matches!(
        registration_refusal(ProposalError::Raft("down".into())),
        DictionaryError::Registration(_)
    ));
}

/// A registration refused because the member leads in a later term refuses
/// its statement as its commit would be, so the statement runs again in that
/// term instead of failing.
#[test]
fn a_registration_asked_for_before_the_election_refuses_the_statement_for_its_term() {
    let refused = registration_refusal(ProposalError::LeadershipChanged { term: 5 });
    assert_eq!(refused, DictionaryError::LeadershipChanged { term: 5 });
    let refused: coordinode_query::executor::runner::ExecutionError = refused.into();
    assert!(
        matches!(
            refused,
            coordinode_query::executor::runner::ExecutionError::LeadershipChanged { term: 5 }
        ),
        "{refused:?}"
    );
}

/// Concurrent first uses of the same names make one proposal between them,
/// not one each: a registration waits for the one in flight and finds the
/// names bound. Each extra proposal is a consensus round the writes of a
/// fresh label waited on in turn (16 writers, 13 of them 108 to 286 ms).
#[test]
fn concurrent_first_uses_of_a_name_make_one_proposal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = crate::Database::open(dir.path()).expect("open");
    // Its own id generator: what it hands out is what this dictionary
    // proposed, whatever the database's own work proposes meanwhile.
    let ids = Arc::new(ProposalIdGenerator::new());
    let dictionary = FieldDictionary::open(
        Arc::clone(&db.engine),
        Arc::clone(&db.pipeline),
        Arc::clone(&ids),
        Arc::clone(&db.oracle),
    )
    .expect("dictionary");
    let used = |ids: &ProposalIdGenerator| ids.next().as_raw();
    let before = used(&ids);
    let writers = 16;
    let start = std::sync::Barrier::new(writers);
    std::thread::scope(|scope| {
        for _ in 0..writers {
            scope.spawn(|| {
                start.wait();
                dictionary
                    .register(&["fresh_a", "fresh_b"], None)
                    .expect("register");
                dictionary.bind_labels(&["Fresh"], None).expect("bind");
                dictionary
                    .register_relationship_types(&["FRESH"], None)
                    .expect("register the type");
            });
        }
    });
    let proposed = used(&ids) - before - 1;
    assert_eq!(
        proposed, 3,
        "one proposal for each kind of name between {writers} writers"
    );

    // Known by now, whichever way they became so, and asked for again among
    // others: nothing is proposed for a known name.
    db.define_edge_type(coordinode_core::schema::definition::EdgeTypeSchema::new(
        "DEFINED",
    ))
    .expect("define");
    let before = used(&ids);
    dictionary
        .register_relationship_types(&["FRESH", "DEFINED", "FRESH"], None)
        .expect("both are known");
    dictionary.bind_labels(&["Fresh"], None).expect("bound");
    assert_eq!(used(&ids) - before - 1, 0);
}

/// An empty label or relationship type is refused to whoever needs it, and no
/// valid name beside it is registered, one a full batch ahead of it included.
/// A definition of a type without a name is refused the same way. An empty
/// document key stays a key.
#[test]
fn an_empty_graph_name_is_refused_with_every_name_beside_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = crate::Database::open(dir.path()).expect("open");
    let many: Vec<String> = (0..MAX_REGISTRATION_BATCH)
        .map(|i| format!("FINE_{i}"))
        .collect();
    let mut over_a_batch: Vec<&str> = many.iter().map(String::as_str).collect();
    over_a_batch.push("");
    let labels = || {
        LocalSchemaStore::new(&db.engine)
            .label_names()
            .expect("labels")
    };
    let before = labels();
    for names in [&["FINE", ""][..], &over_a_batch] {
        assert_eq!(
            db.fields.register_relationship_types(names, None),
            Err(DictionaryError::EmptyGraphName)
        );
        assert_eq!(
            db.fields.bind_labels(names, None),
            Err(DictionaryError::EmptyGraphName)
        );
    }
    let defined = db.define_edge_type(coordinode_core::schema::definition::EdgeTypeSchema::new(""));
    assert!(
        matches!(&defined, Err(crate::db::DatabaseError::CatalogRefused(why)) if why.contains("empty name")),
        "{defined:?}"
    );
    assert!(db.edge_type_names().expect("names").is_empty());
    assert_eq!(labels(), before);

    db.fields
        .register(&["fine", ""], None)
        .expect("an empty document key");
}

/// A budget of a statement ending `millis` from now.
pub(crate) fn ending_in(millis: u64) -> QueryBudget {
    fn now() -> u64 {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let epoch = *EPOCH.get_or_init(std::time::Instant::now);
        u64::try_from(epoch.elapsed().as_nanos()).expect("nanoseconds fit")
    }
    QueryBudget::new(1 << 20).with_deadline(now() + millis * 1_000_000, now)
}

/// A statement's registration or binding waiting behind another one that
/// holds the dictionary's lock ends with the statement: its deadline, or its
/// cancel, refuses it with that reason while the lock is still held, and
/// nothing is published for it. Before, the wait was the holder's.
#[test]
fn a_registration_behind_a_held_lock_ends_with_its_statement() {
    use coordinode_core::budget::CancelFlag;
    let dir = tempfile::tempdir().expect("tempdir");
    let db = crate::Database::open(dir.path()).expect("open");
    let dictionary = &db.fields;
    let started = std::time::Instant::now();
    {
        let _held = dictionary.registering.lock();
        assert_eq!(
            dictionary.register(&["behind_a"], Some(&ending_in(200))),
            Err(DictionaryError::Stopped(BudgetStop::Deadline))
        );
    }
    {
        let _held = dictionary.binding.lock();
        let cancel = CancelFlag::new();
        let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
        let refused = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(200));
                cancel.cancel();
            });
            dictionary.bind_labels(&["Behind"], Some(&budget))
        });
        assert_eq!(
            refused,
            Err(DictionaryError::Stopped(BudgetStop::Cancelled))
        );
    }
    assert!(
        started.elapsed() < std::time::Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    let view = dictionary.view().expect("view");
    assert_eq!(view.lookup("behind_a"), None, "nothing was registered");
    // Free again, the same names go through.
    dictionary
        .register(&["behind_a"], Some(&ending_in(5_000)))
        .expect("register once the lock is free");
    dictionary
        .bind_labels(&["Behind"], Some(&ending_in(5_000)))
        .expect("bind once the lock is free");
}

/// A registration or label binding whose namespace was dropped ahead of it
/// in the log reaches the statement as the unknown namespace it is, through
/// the conversions a publication's or a write's statement takes, not as an
/// untyped dictionary failure the server answers INTERNAL.
#[test]
fn a_registration_of_a_dropped_namespace_is_an_unknown_namespace() {
    let gone = coordinode_core::namespace::NamespaceId::from_raw(34);
    let refused: coordinode_query::executor::runner::ExecutionError =
        registration_refusal(ProposalError::NamespaceDropped(gone)).into();
    let refused = crate::DatabaseError::from(refused);
    assert!(
        matches!(refused, crate::DatabaseError::UnknownNamespace(_)),
        "{refused:?}"
    );
}

/// The refusal reaches the statement as the not-leader refusal every write
/// off the leader gets, not as a dictionary failure.
#[test]
fn a_registration_off_the_leader_is_a_not_leader_statement() {
    let refused: coordinode_query::executor::runner::ExecutionError =
        DictionaryError::NotLeader { leader_id: Some(3) }.into();
    assert!(
        matches!(
            refused,
            coordinode_query::executor::runner::ExecutionError::NotLeader { leader_id: Some(3) }
        ),
        "{refused:?}"
    );
}
