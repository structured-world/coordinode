use super::*;
use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::LocalIndexStore;
use coordinode_storage::engine::transaction::CommitContext;

struct Fixture {
    _dir: tempfile::TempDir,
    engine: StorageEngine,
    oracle: std::sync::Arc<TimestampOracle>,
    interner: FieldInterner,
}

fn fixture() -> Fixture {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // One clock for the engine and its transactions, as a database has.
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1)));
    Fixture {
        engine: StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open engine"),
        _dir: dir,
        oracle,
        interner: FieldInterner::new(),
    }
}

fn commit(txn: &mut Transaction<'_>) -> Result<(), CommitError> {
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).map(|_| ())
}

/// The catalog identity of `label`, bound on first use as a write binds it.
fn label_id(fx: &Fixture, label: &str) -> coordinode_core::schema::label_id::LabelId {
    coordinode_modality::LocalSchemaStore::new(&fx.engine)
        .bind_label(label)
        .expect("bind label")
}

fn put_node(fx: &mut Fixture, node_id: u64, label: &str, props: &[(&str, Value)]) {
    let mut record = NodeRecord::new(label_id(fx, label));
    for (name, value) in props {
        let field = fx.interner.intern(name);
        record.set(field, value.clone());
    }
    let mut txn = Transaction::begin(&fx.engine, Some(&fx.oracle), fx.oracle.next());
    LocalNodeStore
        .put(&mut txn, 1, NodeId::from_raw(node_id), &record)
        .expect("put");
    commit(&mut txn).expect("commit");
}

fn backfill(fx: &Fixture) -> Backfill<'_> {
    Backfill {
        engine: &fx.engine,
        oracle: Some(&fx.oracle),
        interner: &fx.interner,
        shard_id: 1,
        bind_definition: false,
        older_transactions_wait: super::DEFAULT_OLDER_TRANSACTIONS_WAIT,
        progress: None,
        covered: None,
        repair: None,
        stop: None,
        page_bytes: crate::index::lifecycle::DEFAULT_MAINTENANCE_PAGE_BYTES,
    }
}

fn lookup(fx: &Fixture, index: &IndexDefinition, value: &str) -> Vec<u64> {
    let mut txn = Transaction::begin(&fx.engine, Some(&fx.oracle), fx.oracle.next());
    let budget = coordinode_core::budget::QueryBudget::new(
        coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
    );
    let mut ids: Vec<u64> = LocalIndexStore::new(&fx.engine)
        .scan_exact(&mut txn, index, &[Value::String(value.into())], &budget)
        .expect("scan")
        .expect("indexable")
        .into_iter()
        .map(|n| n.as_raw())
        .collect();
    ids.sort_unstable();
    ids
}

fn email(v: &str) -> [(&'static str, Value); 1] {
    [("email", Value::String(v.into()))]
}

/// `descriptor` as the index numbered 1, serving from generation 1: the
/// backfill is driven without a catalog here.
fn bound(descriptor: crate::index::IndexDescriptor) -> IndexDefinition {
    descriptor.bind(
        crate::index::IndexId::from_raw(1),
        crate::index::GenerationId::from_raw(1),
    )
}

/// The nodes of the index's label are indexed, others are not.
#[test]
fn a_backfill_indexes_the_nodes_of_its_label() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    put_node(&mut fx, 2, "User", &email("bob@x"));
    put_node(&mut fx, 3, "Movie", &email("alice@x"));

    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let indexed = backfill(&fx).run(&index, &mut commit).expect("backfill");

    assert_eq!(indexed, 2);
    assert_eq!(lookup(&fx, &index, "alice@x"), vec![1]);
    assert_eq!(lookup(&fx, &index, "bob@x"), vec![2]);
}

/// Stored data that already breaks a unique index stops its build and names
/// the node holding the value.
#[test]
fn a_unique_backfill_stops_at_a_duplicate() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("same@x"));
    put_node(&mut fx, 2, "User", &email("same@x"));

    let index = bound(crate::index::IndexDescriptor::btree("user_email", "User", "email").unique());
    let err = backfill(&fx)
        .run(&index, &mut commit)
        .expect_err("duplicate data");
    assert!(
        matches!(&err, BackfillError::Duplicate(v) if v.holder == NodeId::from_raw(1)),
        "expected a duplicate held by node 1, got {err:?}"
    );
}

/// A page refused because another commit in flight writes the entries it
/// writes waits for that commit and is read again above it.
/// Bug prevented: the page was read again at once, below the same commit,
/// until its refusals ran out and the index was not built.
#[test]
fn a_page_waits_for_the_commit_in_flight_that_refuses_it() {
    use crate::index::held_commits::{waited_for, writing_the_same};
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let held = parking_lot::Mutex::new(None);
    let mut attempts = 0;

    let (waited, built) = std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            backfill(&fx).run(&index, &mut |txn| {
                attempts += 1;
                if attempts == 1 {
                    let writer = writing_the_same(&fx.engine, &fx.oracle, txn);
                    *held.lock() = Some(writer.expect("hold a commit in flight"));
                }
                commit(txn)
            })
        });
        let waited = waited_for(&fx.engine, || build.is_finished());
        drop(held.lock().take());
        (waited, build.join().expect("the build ends"))
    });

    assert!(
        waited,
        "the build ended below the commit after {attempts} attempts: {built:?}"
    );
    assert_eq!(built.expect("built"), 1);
    // The page below the commit's admission, the one held below the commit,
    // and the one above it.
    assert_eq!(attempts, 3);
    assert_eq!(lookup(&fx, &index, "alice@x"), vec![1]);
}

/// A commit that stays in flight holds a page no longer than the build may
/// wait: the build then fails and leaves nothing of the page.
#[test]
fn a_page_refused_past_its_wait_fails_the_build() {
    use crate::index::held_commits::writing_the_same;
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let mut held = None;
    let mut attempts = 0;

    let built = Backfill {
        older_transactions_wait: std::time::Duration::from_millis(20),
        ..backfill(&fx)
    }
    .run(&index, &mut |txn| {
        attempts += 1;
        if attempts == 1 {
            let writer = writing_the_same(&fx.engine, &fx.oracle, txn);
            held = Some(writer.expect("hold a commit in flight"));
        }
        commit(txn)
    });

    assert!(matches!(built, Err(BackfillError::Contended)), "{built:?}");
    assert_eq!(attempts, 2, "waited once, not read again and again");
    drop(held);
    assert!(lookup(&fx, &index, "alice@x").is_empty());
}

/// A page refused because the leadership changed is read again at once: a
/// commit in flight that only keeps its view low did not refuse it.
/// Bug prevented: every refusal waited for whatever was in flight, so a new
/// leader's build stood still for a write that had nothing to do with it.
#[test]
fn a_page_refused_by_a_new_leader_waits_for_no_commit() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let mut held = None;
    let mut attempts = 0;

    let built = Backfill {
        // The commit stays in flight: a build waiting for it fails.
        older_transactions_wait: std::time::Duration::from_millis(20),
        ..backfill(&fx)
    }
    .run(&index, &mut |txn| {
        attempts += 1;
        match attempts {
            1 => {
                let other = crate::index::held_commits::writing_elsewhere(&fx.engine, &fx.oracle);
                held = Some(other.expect("hold a commit in flight"));
                Err(CommitError::LeadershipChanged { term: 2 })
            }
            // The page now reads below the commit in flight.
            2 => Err(CommitError::LeadershipChanged { term: 3 }),
            _ => commit(txn),
        }
    });

    assert_eq!(built.expect("built beside the commit in flight"), 1);
    assert_eq!(attempts, 3);
    drop(held);
    assert_eq!(lookup(&fx, &index, "alice@x"), vec![1]);
}

/// A page the log took nothing of, though no write conflicts with it, is read
/// again at once beside a commit in flight that has nothing to do with it.
/// Bug prevented: these answers reached the build as write conflicts, so it
/// waited for whatever kept its view low.
#[test]
fn a_page_refused_by_the_log_waits_for_no_commit() {
    use crate::index::held_commits::{REFUSED_BY_THE_LOG, commit_refused_with, writing_elsewhere};
    for refusal in &REFUSED_BY_THE_LOG {
        let mut fx = fixture();
        put_node(&mut fx, 1, "User", &email("alice@x"));
        let index = bound(crate::index::IndexDescriptor::btree(
            "user_email",
            "User",
            "email",
        ));
        let mut held = None;
        let mut attempts = 0;

        let built = Backfill {
            // The commit stays in flight: a build waiting for it fails.
            older_transactions_wait: std::time::Duration::from_millis(20),
            ..backfill(&fx)
        }
        .run(&index, &mut |txn| {
            attempts += 1;
            if attempts == 1 {
                let other = writing_elsewhere(&fx.engine, &fx.oracle);
                held = Some(other.expect("hold a commit in flight"));
            }
            // The second page reads below the commit in flight.
            if attempts <= 2 {
                return commit_refused_with(txn, refusal);
            }
            commit(txn)
        });

        assert!(matches!(built, Ok(1)), "{refusal:?}: {built:?}");
        assert_eq!(attempts, 3, "{refusal:?}");
        drop(held);
        assert_eq!(lookup(&fx, &index, "alice@x"), vec![1], "{refusal:?}");
    }
}

/// A page whose node was written above a commit in flight waits for that
/// commit: every view below it shows the node as it was.
/// Bug prevented: the page was read again at once, at the same old view,
/// until its refusals ran out.
#[test]
fn a_page_waits_for_the_commit_its_changed_node_is_above() {
    use crate::index::held_commits::{waited_for, writing_elsewhere};
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let mut node = NodeRecord::new(label_id(&fx, "User"));
    node.set(fx.interner.intern("email"), Value::String("bob@x".into()));
    let held = parking_lot::Mutex::new(None);
    let mut attempts = 0;
    let mut first = None;

    let (waited, built) = std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            backfill(&fx).run(&index, &mut |txn| {
                attempts += 1;
                if attempts > 1 {
                    return commit(txn);
                }
                let other = writing_elsewhere(&fx.engine, &fx.oracle);
                *held.lock() = Some(other.expect("hold a commit in flight"));
                let mut writer = Transaction::begin(&fx.engine, Some(&fx.oracle), fx.oracle.next());
                LocalNodeStore
                    .put(&mut writer, 1, NodeId::from_raw(1), &node)
                    .expect("put");
                commit(&mut writer).expect("the writer lands above it");
                let refused = commit(txn);
                first = Some(matches!(refused, Err(CommitError::RevisionMismatch { .. })));
                refused
            })
        });
        let waited = waited_for(&fx.engine, || build.is_finished());
        drop(held.lock().take());
        (waited, build.join().expect("the build ends"))
    });

    assert!(waited, "the build ended below the commit: {built:?}");
    assert_eq!(built.expect("built"), 1);
    assert_eq!(first, Some(true), "refused for the row it read");
    // The page that saw the node unchanged, and the one above both commits:
    // the one between them is refused before it is committed.
    assert_eq!(attempts, 2);
    assert!(lookup(&fx, &index, "alice@x").is_empty());
    assert_eq!(lookup(&fx, &index, "bob@x"), vec![1]);
}

/// A page whose node writers keep changing, with no commit in flight to wait
/// for, is refused a bounded number of times and then fails the build.
#[test]
fn a_page_losing_to_writers_gives_up() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let mut node = NodeRecord::new(label_id(&fx, "User"));
    node.set(fx.interner.intern("email"), Value::String("alice@x".into()));
    let mut attempts = 0;

    let built = backfill(&fx).run(&index, &mut |txn| {
        attempts += 1;
        let mut writer = Transaction::begin(&fx.engine, Some(&fx.oracle), fx.oracle.next());
        LocalNodeStore
            .put(&mut writer, 1, NodeId::from_raw(1), &node)
            .expect("put");
        commit(&mut writer).expect("the writer wins");
        commit(txn)
    });

    assert!(matches!(built, Err(BackfillError::Contended)), "{built:?}");
    assert_eq!(attempts, MAX_PAGE_CONFLICTS + 1);
}

/// A page whose repairs never end its duplicate (each one runs, and the page
/// read again still holds the same two values) is refused once it has used
/// the repairs a page may need, instead of repairing forever.
#[test]
fn a_page_whose_repairs_never_end_its_duplicate_is_refused() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("same@x"));
    put_node(&mut fx, 2, "User", &email("same@x"));
    let index = bound(crate::index::IndexDescriptor::btree("user_email", "User", "email").unique());
    let calls = std::cell::Cell::new(0usize);
    let run = |node: NodeId, value: Option<&Value>| {
        assert_eq!(node, NodeId::from_raw(2));
        assert_eq!(value, Some(&Value::String("same@x".into())));
        calls.set(calls.get() + 1);
        Ok(())
    };

    let err = Backfill {
        repair: Some(DuplicateRepairer {
            property: "email",
            run: &run,
        }),
        ..backfill(&fx)
    }
    .run(&index, &mut commit)
    .expect_err("the duplicate never ends");

    assert!(matches!(err, BackfillError::Contended), "{err:?}");
    assert_eq!(calls.get(), MAX_PAGE_REPAIRS, "bounded, then refused");
    assert!(
        lookup(&fx, &index, "same@x").is_empty(),
        "the page committed nothing"
    );
}

/// A backfill page holds no more than its bytes: a node whose index entries
/// alone take more than a page may (a list value expanded into many tuples)
/// refuses the build with the budget's refusal, committing nothing, instead
/// of growing without a bound. A page of smaller nodes under the same bytes
/// still indexes.
#[test]
fn a_backfill_page_holds_no_more_than_its_bytes() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("small@x"));
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let page_bytes = 64 * 1024;
    let indexed = Backfill {
        page_bytes,
        ..backfill(&fx)
    }
    .run(&index, &mut commit)
    .expect("a small node fits");
    assert_eq!(indexed, 1);

    // One string per entry, together well past the page.
    let wide: Vec<Value> = (0..4096)
        .map(|i| Value::String(format!("{i:0>64}")))
        .collect();
    put_node(&mut fx, 2, "User", &[("email", Value::Array(wide))]);
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email_2",
        "User",
        "email",
    ));
    let err = Backfill {
        page_bytes,
        ..backfill(&fx)
    }
    .run(&index, &mut commit)
    .expect_err("the wide node does not fit a page");
    assert!(
        err.budget_stop().is_some(),
        "refused by the budget: {err:?}"
    );
    // Halved down to the wide node alone, which commits nothing; the page
    // before it, of the small node, committed on its own.
    assert!(
        lookup(&fx, &index, &format!("{:0>64}", 7)).is_empty(),
        "nothing of the wide node is committed"
    );
    assert_eq!(lookup(&fx, &index, "small@x"), vec![1]);
}

/// A sparse index skips a node missing the property.
#[test]
fn a_sparse_backfill_skips_missing_values() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &[("bio", Value::String("dev".into()))]);
    put_node(&mut fx, 2, "User", &[("name", Value::String("bob".into()))]);

    let index = bound(crate::index::IndexDescriptor::btree("user_bio", "User", "bio").sparse());
    assert_eq!(backfill(&fx).run(&index, &mut commit).expect("backfill"), 1);
}

/// A label larger than a page is indexed whole, one committed transaction
/// per page.
#[test]
fn a_backfill_spans_pages() {
    let mut fx = fixture();
    let total = PAGE as u64 * 2 + 7;
    for id in 1..=total {
        put_node(&mut fx, id, "User", &email(&format!("u{id}@x")));
    }
    let index = bound(crate::index::IndexDescriptor::btree("user_email", "User", "email").unique());
    let mut commits = 0;
    let indexed = backfill(&fx)
        .run(&index, &mut |txn| {
            commits += 1;
            commit(txn)
        })
        .expect("backfill");
    assert_eq!(indexed, total);
    assert_eq!(commits, 3);
    assert_eq!(lookup(&fx, &index, &format!("u{total}@x")), vec![total]);
}

/// A backfill reports the wait for older transactions, then the entries
/// committed after every page, ending at its total.
#[test]
fn a_backfill_reports_its_progress_per_page() {
    let mut fx = fixture();
    let total = PAGE as u64 + 3;
    for id in 1..=total {
        put_node(&mut fx, id, "User", &email(&format!("u{id}@x")));
    }
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let reports = std::cell::RefCell::new(Vec::new());
    let record = |p: BackfillProgress| reports.borrow_mut().push(p);
    let mut run = backfill(&fx);
    run.progress = Some(&record);
    run.run(&index, &mut |txn| commit(txn)).expect("backfill");

    assert_eq!(
        reports.into_inner(),
        [
            BackfillProgress::AwaitingOlderTransactions,
            BackfillProgress::Indexed(0),
            BackfillProgress::Indexed(PAGE as u64),
            BackfillProgress::Indexed(total),
        ]
    );
}

/// After every committed page the backfill tells the last node key it read,
/// so a writer knows which stored nodes already have their entries.
#[test]
fn a_backfill_tells_the_key_it_covered_through_per_page() {
    let mut fx = fixture();
    let total = PAGE as u64 + 3;
    for id in 1..=total {
        put_node(&mut fx, id, "User", &email(&format!("u{id}@x")));
    }
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let covered = std::cell::RefCell::new(Vec::new());
    let record = |key: &[u8]| covered.borrow_mut().push(key.to_vec());
    let mut run = backfill(&fx);
    run.covered = Some(&record);
    run.run(&index, &mut |txn| commit(txn)).expect("backfill");

    let node_key =
        |id: u64| coordinode_core::graph::node::encode_node_key(1, NodeId::from_raw(id)).to_vec();
    assert_eq!(
        covered.into_inner(),
        [node_key(PAGE as u64), node_key(total)]
    );
}

/// A node a writer changes after a page read it makes that page conflict at
/// commit; the page is read again, so the index holds the node's new value
/// and no entry for the old one.
#[test]
fn a_page_that_read_a_changed_node_is_read_again() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));
    let field = fx.interner.intern("email");
    let user = label_id(&fx, "User");

    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    let engine = &fx.engine;
    let oracle = &fx.oracle;
    let mut first = true;
    let indexed = backfill(&fx)
        .run(&index, &mut |txn| {
            if std::mem::take(&mut first) {
                // A writer changes the node between the page's read and its
                // commit.
                let mut record = NodeRecord::new(user);
                record.set(field, Value::String("changed@x".into()));
                let mut writer = Transaction::begin(engine, Some(oracle), oracle.next());
                LocalNodeStore
                    .put(&mut writer, 1, NodeId::from_raw(1), &record)
                    .expect("put");
                commit(&mut writer).expect("writer commit");
            }
            commit(txn)
        })
        .expect("backfill");

    assert_eq!(indexed, 1);
    assert_eq!(lookup(&fx, &index, "changed@x"), vec![1]);
    assert!(
        lookup(&fx, &index, "alice@x").is_empty(),
        "the value the node no longer holds must not be indexed"
    );
}

/// A build whose definition record moves (a drop, or a rebuild into another
/// generation) before one of its pages commits stops, and that page writes
/// no entry into the generation it was filling.
#[test]
fn a_page_of_a_replaced_definition_writes_nothing() {
    let mut fx = fixture();
    put_node(&mut fx, 1, "User", &email("alice@x"));

    let store = LocalIndexStore::new(&fx.engine);
    let (engine, oracle) = (&fx.engine, &fx.oracle);
    // A catalog write of its own, as a statement commits one.
    let put = |def: &IndexDefinition| {
        let mut txn = Transaction::begin(engine, Some(oracle), oracle.next());
        store.put_definition_txn(&mut txn, def).expect("stage");
        commit(&mut txn).expect("commit definition");
    };
    let index = bound(crate::index::IndexDescriptor::btree(
        "user_email",
        "User",
        "email",
    ));
    put(&index);
    assert!(
        store
            .definition_version(index.id)
            .expect("version")
            .is_some()
    );

    let mut build = backfill(&fx);
    build.bind_definition = true;
    let mut first = true;
    let err = build
        .run(&index, &mut |txn| {
            if std::mem::take(&mut first) {
                // The record moves between the page's read and its commit.
                let mut moved = index.clone();
                moved.generation = crate::index::GenerationId::from_raw(2);
                put(&moved);
            }
            commit(txn)
        })
        .expect_err("the definition moved");
    assert!(matches!(err, BackfillError::Superseded), "{err:?}");
    assert!(
        lookup(&fx, &index, "alice@x").is_empty(),
        "a page of the superseded build must not land"
    );
}
