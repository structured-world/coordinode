use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::graph::types::Value;
use coordinode_modality::{DuplicateRepairRecord, LocalNodeStore, NodeStore as _};

use super::test_env::{Fault, TestEnv, commit};
use super::*;
use crate::index::IndexDescriptor;

fn env() -> Arc<TestEnv> {
    let env = TestEnv::open();
    let mut fields = FieldInterner::new();
    fields.intern("email");
    env.set_fields(&fields);
    env
}

/// What these tests do with a member: write users, admit index builds as
/// CREATE INDEX does, and read back records, definitions and entries.
trait Users {
    fn put_user(&self, id: u64, email: &str);
    fn admit(&self, descriptor: IndexDescriptor, on_failure: BuildFailure) -> IndexDefinition;
    fn record(&self, def: &IndexDefinition) -> Option<IndexBuildRecord>;
    fn stored(&self, def: &IndexDefinition) -> Option<IndexDefinition>;
    fn holders(&self, def: &IndexDefinition, email: &str) -> Vec<u64>;
}

impl Users for TestEnv {
    fn put_user(&self, id: u64, email: &str) {
        let mut record = NodeRecord::new(self.label_id("User"));
        let field = self.fields_now().lookup("email").expect("email field");
        record.set(field, Value::String(email.into()));
        let mut txn = self.begin();
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(id), &record)
            .expect("put");
        commit(&mut txn).expect("commit node");
    }

    /// Publish `descriptor` as building with its build admitted, in one
    /// catalog commit, as CREATE INDEX does.
    fn admit(&self, descriptor: IndexDescriptor, on_failure: BuildFailure) -> IndexDefinition {
        let store = LocalIndexStore::new(&self.engine);
        let mut descriptor = descriptor;
        descriptor.state = IndexState::Building {
            written: 0,
            estimated_total: 0,
        };
        let mut txn = self.begin();
        let def = store
            .publish_definition_txn(&mut txn, descriptor)
            .expect("publish");
        store
            .put_build_txn(
                &mut txn,
                &IndexBuildRecord::accepted(def.id, def.generation, on_failure),
                None,
            )
            .expect("admit build");
        commit(&mut txn).expect("commit publication");
        self.registry
            .register_published(&self.engine, def.id)
            .expect("register");
        def
    }

    fn record(&self, def: &IndexDefinition) -> Option<IndexBuildRecord> {
        LocalIndexStore::new(&self.engine)
            .load_build(def.generation)
            .expect("load build")
            .map(|(record, _)| record)
    }

    fn stored(&self, def: &IndexDefinition) -> Option<IndexDefinition> {
        LocalIndexStore::new(&self.engine)
            .load_definition(def.id)
            .expect("load definition")
    }

    fn holders(&self, def: &IndexDefinition, email: &str) -> Vec<u64> {
        let mut txn = self.begin();
        let budget = coordinode_core::budget::QueryBudget::new(
            coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
        );
        let mut ids: Vec<u64> = LocalIndexStore::new(&self.engine)
            .scan_exact(&mut txn, def, &[Value::String(email.into())], &budget)
            .expect("scan")
            .expect("indexable")
            .into_iter()
            .map(NodeId::as_raw)
            .collect();
        ids.sort_unstable();
        ids
    }
}

/// A transaction older than every build submitted after it: a backfill
/// waits for it to end before it reads, so the build stays unfinished while
/// it is held.
fn older_transaction(env: &TestEnv) -> Transaction<'_> {
    env.begin()
}

fn service(env: &Arc<TestEnv>) -> IndexBuildService {
    env.service(2)
}

/// Wait until an executor other than `besides` holds the build of `def`,
/// and return its token.
fn await_running(env: &TestEnv, def: &IndexDefinition, besides: Option<u64>) -> u64 {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        if let BuildState::Running { executor } = env.record(def).expect("record").state
            && Some(executor) != besides
        {
            return executor;
        }
        assert!(std::time::Instant::now() < deadline, "never taken");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The build of an admitted index runs on the service, not on the caller:
/// the caller only waits, and the outcome publishes the index ready with
/// its record and its entries.
#[test]
fn an_admitted_build_runs_on_the_engine_and_publishes_the_index() {
    let env = env();
    env.put_user(1, "a@x");
    env.put_user(2, "b@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(
            outcome,
            Some(IndexBuildOutcome::Published { indexed: Some(2) })
        ),
        "{outcome:?}"
    );
    assert_eq!(env.stored(&def).expect("defined").state, IndexState::Ready);
    assert_eq!(
        env.record(&def).expect("record").state,
        BuildState::Published
    );
    assert_eq!(env.holders(&def, "a@x"), [1]);
    assert_eq!(
        env.registry.get_by_id(def.id).expect("registered").state,
        IndexState::Ready
    );
}

/// A waiter that gives up does not cancel the build: it goes on, and a
/// later wait finds it published.
#[test]
fn a_waiter_that_gives_up_cancels_nothing() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);

    builds.submit(def.generation).expect("submit");
    let taken_by = std::time::Instant::now() + Duration::from_secs(20);
    while !matches!(
        env.record(&def).expect("record").state,
        BuildState::Running { .. }
    ) {
        assert!(std::time::Instant::now() < taken_by, "never taken");
        std::thread::sleep(Duration::from_millis(5));
    }
    let early = builds
        .wait(def.generation, Some(Duration::from_millis(100)))
        .expect("wait");
    assert!(early.is_none(), "the build waits for the older transaction");

    drop(older);
    let outcome = builds.wait(def.generation, None).expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "a@x"), [1]);
}

/// Cancelling a build of a new index withdraws the index in the same
/// commit as the cancellation, and the executor, fenced, writes nothing
/// more and reports the cancellation.
#[test]
fn a_cancelled_build_withdraws_the_index_it_was_creating() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);
    builds.submit(def.generation).expect("submit");

    assert!(builds.cancel(def.generation).expect("cancel"));
    drop(older);
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
        "{outcome:?}"
    );
    assert_eq!(
        env.record(&def).expect("record").state,
        BuildState::Cancelled
    );
    assert!(env.stored(&def).is_none(), "the index is withdrawn");
    assert!(env.registry.get_by_id(def.id).is_none());
    assert!(env.holders(&def, "a@x").is_empty(), "no entry was written");
    assert!(
        !builds.cancel(def.generation).expect("cancel again"),
        "a build with an outcome is not cancelled again"
    );
}

/// Stored data that breaks a new unique index fails its build: the index
/// is withdrawn and the waiter is told which node holds the value.
#[test]
fn a_duplicate_withdraws_a_new_unique_index() {
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    let env = env();
    let [node_tree, _] = coordinode_modality::LocalNodeStore::row_trees(&env.engine);
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    // An unrelated commit in flight below the index's publication, to the
    // build's end: one write of a node row outside every shard.
    let (_, unrelated) = env
        .engine
        .pending_commits()
        .admit(
            || env.oracle.as_ref().expect("an oracle").next().as_raw(),
            vec![(node_tree, b"unrelated".to_vec())],
            Vec::new(),
            (
                EffectOwner::Namespace(env.engine.namespace()),
                Footprint::SinglePoint,
            ),
            AdmissionWait::Refuse,
            None,
        )
        .expect("hold an unrelated key");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email").unique(),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");
    drop(unrelated);

    assert!(
        matches!(
            &outcome,
            Some(IndexBuildOutcome::Failed(BuildError::Duplicate(v)))
                if v.holder == NodeId::from_raw(1)
        ),
        "{outcome:?}"
    );
    // The duplicate is named by the stored outcome too, for whoever asks
    // after the waiter is gone.
    let state = env.record(&def).expect("record").state;
    assert!(
        matches!(&state, BuildState::Failed { reason, cause: None } if reason.contains("same@x")),
        "{state:?}"
    );
    assert!(env.stored(&def).is_none());
    assert!(env.holders(&def, "same@x").is_empty());
    // Its name goes with it: the withdrawal read the binding the
    // publication wrote, above the commit that was in flight.
    assert_eq!(
        LocalIndexStore::new(&env.engine)
            .resolve_name("user_email")
            .expect("resolve"),
        None,
        "the withdrawn index kept its name"
    );
}

/// A rebuild the stored data refuses keeps its index, failed: the index
/// stays defined so its constraint still holds for new writes.
#[test]
fn a_refused_rebuild_keeps_its_index_failed() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email").unique(),
        BuildFailure::Keep,
    );
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Failed(_))),
        "{outcome:?}"
    );
    assert!(matches!(
        env.stored(&def).expect("kept").state,
        IndexState::Failed { .. }
    ));
    assert!(matches!(
        env.registry
            .get_by_id(def.id)
            .expect("still registered")
            .state,
        IndexState::Failed { .. }
    ));
}

/// A build admitted and never finished, as after a crash, is taken up by
/// the service of the next process and runs to its outcome.
#[test]
fn an_unfinished_build_is_resumed() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );

    let builds = service(&env);
    let resumed = builds.resume().expect("resume");
    assert_eq!(resumed, [def.generation]);
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    assert!(builds.resume().expect("resume again").is_empty());
}

/// A member that cannot lead when it takes a build changes nothing: the
/// build is neither taken nor failed, its executor ends without an outcome,
/// and the record still waits for one. A later take, once the member leads,
/// finishes it.
#[test]
fn a_build_a_member_cannot_take_is_left_for_the_next_take() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    env.inject(Some(Fault::NotLeader));

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait_here(def.generation);
    assert!(outcome.is_none(), "not taken, so no outcome: {outcome:?}");
    assert_eq!(
        env.record(&def).expect("record").state,
        BuildState::Accepted
    );

    env.inject(None);
    assert_eq!(builds.resume().expect("resume"), [def.generation]);
    let outcome = builds.wait_here(def.generation);
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
}

/// Mark this member's copy of `generation` unfit, as a guard an earlier run
/// left open does at the next open, and admit what the mark asks for.
fn mark_and_admit(env: &TestEnv, builds: &IndexBuildService, generation: GenerationId) {
    let store = LocalIndexStore::new(&env.engine);
    let copy = store.local_copy(generation).expect("a copy here");
    store.mark_unfit_here(copy).expect("mark");
    env.registry.load_all(&env.engine).expect("load");
    assert!(env.registry.is_suspect(generation));
    builds.resume_checks().expect("admit");
}

/// Wait for the local check of `generation` to end.
fn await_local_check(builds: &IndexBuildService, generation: GenerationId) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while builds.local_check_running(generation) {
        assert!(
            std::time::Instant::now() < deadline,
            "the local check never ended"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A member that takes no writes cannot run the shared check, which proves
/// only the copy of the member running it; it checks its own copy against
/// its own records, writing nothing shared. A copy that agrees serves
/// again; one missing an entry stays unfit here and answers from the
/// records.
#[test]
fn a_member_that_takes_no_writes_checks_its_own_copy() {
    let env = env();
    env.put_user(1, "a@x");
    env.put_user(2, "b@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    builds.submit(def.generation).expect("submit");
    assert!(matches!(
        builds.wait_here(def.generation),
        Some(IndexBuildOutcome::Published { .. })
    ));
    env.inject(Some(Fault::NotLeader));

    // The check may end before the admission returns, so it is proved by
    // what it leaves: the mark lifted with no shared integrity record, which
    // only a check of this member's own copy does.
    mark_and_admit(&env, &builds, def.generation);
    await_local_check(&builds, def.generation);
    assert!(
        !env.registry.is_suspect(def.generation),
        "agrees: serves again"
    );
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_unfit_here()
            .expect("marks")
            .is_empty()
    );
    assert!(
        LocalIndexStore::new(&env.engine)
            .load_integrity(def.generation)
            .expect("read")
            .is_none(),
        "checked here: no shared integrity record"
    );

    // b's entry lost on this member alone: its copy disagrees.
    let tuple = coordinode_core::index::encoding::encode_tuple(&[Value::String("b@x".into())])
        .expect("tuple");
    env.engine
        .delete(
            coordinode_storage::engine::partition::Partition::Idx,
            &coordinode_core::index::encoding::encode_entry_key(def.generation, &tuple, 2),
        )
        .expect("lose b's entry");
    mark_and_admit(&env, &builds, def.generation);
    await_local_check(&builds, def.generation);
    assert!(
        env.registry.is_suspect(def.generation),
        "a copy missing an entry stays unfit here"
    );
    assert!(
        LocalIndexStore::new(&env.engine)
            .load_integrity(def.generation)
            .expect("read")
            .is_none(),
        "nothing shared was written: no integrity record"
    );
}

/// Lose the entry of user `id` under `email` in `def`.
fn lose_entry(env: &TestEnv, def: &IndexDefinition, email: &str, id: u64) {
    let tuple = coordinode_core::index::encoding::encode_tuple(&[Value::String(email.into())])
        .expect("tuple");
    env.engine
        .delete(
            coordinode_storage::engine::partition::Partition::Idx,
            &coordinode_core::index::encoding::encode_entry_key(def.generation, &tuple, id),
        )
        .expect("lose the entry");
}

/// A check whose environment fails part way concludes nothing: it reports
/// the failure, writes no repair, and leaves the generation unverified; once
/// the environment is back, the next check finds and repairs the damage.
#[test]
fn a_check_whose_environment_fails_concludes_nothing() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.inject(Some(Fault::FieldsUnavailable));
    let operation = builds.request_check(def.id).expect("check");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(&outcome, Some(CheckOutcome::Failed(reason)) if reason.contains("field dictionary")),
        "{outcome:?}"
    );
    assert!(env.holders(&def, "b@x").is_empty(), "no repair written");
    assert!(
        !matches!(
            LocalIndexStore::new(&env.engine)
                .load_integrity(def.generation)
                .expect("read")
                .map(|(record, _)| record.integrity),
            Some(coordinode_modality::Integrity::Verified)
        ),
        "a failed check verifies nothing"
    );

    env.inject(None);
    let operation = builds.request_check(def.id).expect("check");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
}

/// A check that finds nothing records its pass and its conclusion in one
/// catalog commit: its acceptance, its take and that commit, three in all.
/// Each catalog commit is a journal write the member syncs, so a separate
/// progress commit before the conclusion would cost a clean check a sync.
#[test]
fn a_clean_check_concludes_in_the_commit_that_records_its_pass() {
    let (env, builds, def) = member_with_users();
    let before = env.catalog_commits();
    let operation = builds.request_check(def.id).expect("check");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 0, .. })),
        "{outcome:?}"
    );
    assert_eq!(
        env.catalog_commits() - before,
        3,
        "accept, take, and one commit for the pass with its conclusion"
    );
}

/// A repair commits only while the record it read is as it read it: a write
/// moving the record between the check's read and the repair's commit
/// refuses the repair, and the next pass repairs the record as it stands.
/// The stale entry is never written.
#[test]
fn a_repair_raced_by_a_write_repairs_the_record_as_it_stands() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    // The repair of b's entry waits to commit; b moves meanwhile, its
    // record written without its entry, as a second loss would leave it.
    env.put_user(2, "c@x");
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    assert!(
        env.holders(&def, "b@x").is_empty(),
        "no stale entry for b@x"
    );
    assert_eq!(env.holders(&def, "c@x"), vec![2], "the record as it stands");
}

/// A repair commits only while the index still serves from the checked
/// generation: a rebuild between the check's read and the repair's commit
/// refuses the repair, and the check ends cancelled, leaving the rebuild's
/// generation to its own build.
#[test]
fn a_repair_raced_by_a_rebuild_is_refused() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    let stored = env.stored(&def).expect("definition");
    let rebuilt = std::thread::spawn({
        let builds = builds.clone();
        move || builds.rebuild(stored)
    });
    // The rebuild's catalog commit lands while the repair is held; its
    // backfill pages wait behind the hold too.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while env
        .stored(&def)
        .is_none_or(|d| d.generation == def.generation)
    {
        assert!(std::time::Instant::now() < deadline, "never rebuilt");
        std::thread::sleep(Duration::from_millis(5));
    }
    env.release_pages();
    let rebuilt = rebuilt.join().expect("rebuild thread").expect("rebuild");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(
            outcome,
            Some(CheckOutcome::Cancelled | CheckOutcome::Failed(_))
        ),
        "the check of a generation no longer served concludes nothing: {outcome:?}"
    );
    assert!(matches!(
        builds.wait_here(rebuilt.generation),
        Some(IndexBuildOutcome::Published { .. })
    ));
    assert_eq!(env.holders(&rebuilt, "b@x"), vec![2], "the rebuild has b");
}

/// An index dropped while its check's repair waits to commit takes no
/// repair: the check concludes nothing of the dropped generation and leaves
/// no entry in it, not even the one the pass found missing.
#[test]
fn a_repair_raced_by_a_drop_writes_nothing() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    store.delete_definition_txn(&mut txn, &def).expect("drop");
    store.clear_txn(&mut txn, def.generation).expect("clear");
    commit(&mut txn).expect("commit the drop");
    drop(txn);
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(
            outcome,
            Some(CheckOutcome::Cancelled | CheckOutcome::Failed(_))
        ),
        "the check of a dropped index concludes nothing: {outcome:?}"
    );
    assert!(env.stored(&def).is_none(), "still dropped");
    assert!(env.holders(&def, "b@x").is_empty(), "no repair landed");
    assert!(env.holders(&def, "a@x").is_empty(), "the clear stands");
}

/// A repair is bound to the check its executor holds: one held at its
/// commit while the check is cancelled (or taken over by another executor,
/// which moves the same record) commits nothing, and the check ends
/// cancelled with the damage left for the next one.
#[test]
fn a_repair_of_a_cancelled_check_commits_nothing() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    assert!(builds.cancel_check(operation).expect("cancel"), "cancelled");
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert_eq!(outcome, Some(CheckOutcome::Cancelled));
    assert!(
        env.holders(&def, "b@x").is_empty(),
        "the cancelled check's repair did not commit"
    );
}

/// A record deleted while the repair of its missing entry waits to commit
/// takes no entry: the repair is bound to the record as it read it, and the
/// next pass finds nothing left to repair.
#[test]
fn a_repair_raced_by_a_delete_writes_no_entry() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    let mut txn = env.begin();
    LocalNodeStore
        .delete(&mut txn, 1, NodeId::from_raw(2))
        .expect("stage the delete");
    commit(&mut txn).expect("delete b");
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    assert!(
        env.holders(&def, "b@x").is_empty(),
        "no entry for a deleted record"
    );
    assert_eq!(env.holders(&def, "a@x"), vec![1], "the rest untouched");
}

/// A check taken over by another executor (a second service resuming it, as
/// a new leader does) is that executor's alone: the first executor's repair,
/// held at its commit across the takeover, commits nothing, and the check
/// ends once, repaired by the executor that holds it.
#[test]
fn a_check_taken_over_is_repaired_by_its_new_executor_only() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    let store = LocalIndexStore::new(&env.engine);
    let first = store
        .load_integrity(def.generation)
        .expect("read")
        .and_then(|(record, _)| record.check)
        .map(|check| check.state)
        .expect("the first executor's check");
    let successor = service(&env);
    let resumed = successor.resume_checks().expect("take it over");
    assert_eq!(resumed, vec![def.generation]);
    // The successor's take lands before its own first page, which the hold
    // keeps from committing too.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let state = store
            .load_integrity(def.generation)
            .expect("read")
            .and_then(|(record, _)| record.check)
            .map(|check| check.state);
        if state.as_ref().is_some_and(|s| *s != first) {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "never taken over");
        std::thread::sleep(Duration::from_millis(5));
    }
    env.release_pages();
    let outcome = successor
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    let record = store
        .load_integrity(def.generation)
        .expect("read")
        .expect("record")
        .0;
    assert_eq!(
        record.check.as_ref().map(|c| c.repaired),
        Some(1),
        "repaired once, by the executor that held the check"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
    assert_eq!(
        builds
            .wait_check(operation, Some(Duration::from_secs(30)))
            .expect("wait"),
        outcome,
        "both services report the one outcome"
    );
}

/// A write to the integrity record that leaves the check with its executor
/// (a report recorded against the generation, say) refuses the repair held
/// over it, but not the check: the next pass, still this executor's,
/// repairs the damage and the check verifies.
#[test]
fn a_record_write_that_keeps_the_check_does_not_cost_the_check() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    let store = LocalIndexStore::new(&env.engine);
    let (record, version) = store
        .load_integrity(def.generation)
        .expect("read")
        .expect("the check's record");
    let mut txn = env.begin();
    store
        .put_integrity_txn(&mut txn, &record, Some(version))
        .expect("stage");
    commit(&mut txn).expect("rewrite the record, the check still held");
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2], "repaired by this check");
}

/// A report of a disagreement a check already repaired, recorded after the
/// check verified the generation (a read met the damage before the check and
/// its report waited in the queue), changes nothing: the generation stays
/// verified and no check is admitted for it.
#[test]
fn a_report_of_damage_already_repaired_leaves_the_generation_verified() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    let operation = builds.request_check(def.id).expect("check");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "{outcome:?}"
    );

    let tuple = coordinode_core::index::encoding::encode_tuple(&[Value::String("b@x".into())])
        .expect("tuple");
    builds.record_reports(vec![crate::index::registry::IntegrityReport {
        index: def.id,
        generation: def.generation,
        found: coordinode_modality::Mismatch::Missing {
            node: 2,
            valid_from: None,
            tuple,
        },
    }]);

    let (record, _) = LocalIndexStore::new(&env.engine)
        .load_integrity(def.generation)
        .expect("read")
        .expect("a record");
    assert_eq!(record.integrity, coordinode_modality::Integrity::Verified);
    assert!(!record.check_pending(), "no check admitted for it");
}

/// A new check admitted right after a check concluded (a report of the
/// damage it just repaired, recorded late, admits one) leaves the outcome the
/// first check recorded: its waiter is told that outcome, not a cancellation
/// read off the new check's state.
#[test]
fn a_check_followed_at_once_by_another_reports_its_own_outcome() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    let generation = def.generation;
    // Weak: the hook lives in the environment it writes through.
    let member = Arc::downgrade(&env);
    env.after_catalog_commit(move |engine| {
        let Some(member) = member.upgrade() else {
            return true;
        };
        let store = LocalIndexStore::new(engine);
        let Some((mut record, version)) = store.load_integrity(generation).expect("read") else {
            return false;
        };
        if record
            .check
            .as_ref()
            .is_none_or(|c| c.state != coordinode_modality::CheckState::Done)
        {
            return false;
        }
        record.admit_check();
        let mut txn = member.begin();
        store
            .put_integrity_txn(&mut txn, &record, Some(version))
            .expect("stage");
        commit(&mut txn).expect("admit the next check");
        true
    });
    let operation = builds.request_check(def.id).expect("check");
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2], "repaired");
}

/// Run `act` once, right after the check of `generation` recorded its
/// conclusion and before its executor lifts this member's mark and hands the
/// outcome over.
fn once_concluded(env: &TestEnv, generation: GenerationId, act: impl Fn() + Send + 'static) {
    env.after_catalog_commit(move |engine| {
        let concluded = LocalIndexStore::new(engine)
            .load_integrity(generation)
            .expect("read")
            .and_then(|(record, _)| record.check)
            .is_some_and(|check| check.state == coordinode_modality::CheckState::Done);
        if concluded {
            act();
        }
        concluded
    });
}

/// Wait until no check of `def` is pending in the catalog or runs here, and
/// return its integrity record.
fn await_settled(
    env: &TestEnv,
    builds: &IndexBuildService,
    def: &IndexDefinition,
) -> coordinode_modality::IndexIntegrityRecord {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let status_now = || {
        builds
            .checks()
            .expect("checks")
            .into_iter()
            .find(|status| status.generation == def.generation)
            .expect("a record")
    };
    loop {
        // The record is read again once the executor is seen gone: read
        // before, it may miss a check admitted while that one concluded.
        let ran = status_now().running_here;
        let status = status_now();
        if !ran && !status.running_here && !status.record.check_pending() {
            return status.record;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "a check admitted here is run by nobody: {:?}, suspect here: {}",
            status.record,
            env.registry.is_suspect(def.generation)
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// This member's mark asks for a check again while the check it asked for
/// before has recorded its conclusion and not yet lifted the mark, as an open
/// does whose maintenance thread admitted the mark first. The copy is proved
/// by then: no further check is admitted, the outcome of the one that
/// repaired it stays, and the generation serves.
#[test]
fn a_mark_its_check_answered_for_admits_no_other_check() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    assert!(env.holders(&def, "b@x").is_empty(), "the entry is lost");
    let again = builds.clone();
    once_concluded(&env, def.generation, move || {
        again.resume_checks().expect("admit once more");
    });
    mark_and_admit(&env, &builds, def.generation);

    let outcome = builds
        .wait_check(def.generation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "{outcome:?}"
    );
    let record = await_settled(&env, &builds, &def);
    assert_eq!(record.integrity, coordinode_modality::Integrity::Verified);
    assert_eq!(
        record.check.map(|check| check.repaired),
        Some(1),
        "the check that repaired the copy is the latest one"
    );
    assert!(!env.registry.is_suspect(def.generation), "it serves again");
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_unfit_here()
            .expect("marks")
            .is_empty(),
        "the mark is lifted"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
}

/// How long a test waits for what must come.
const PATIENCE: Duration = Duration::from_secs(30);

/// Wait for the check of `generation` on a thread of its own; back once it
/// waits.
fn waiting(
    builds: &IndexBuildService,
    generation: GenerationId,
) -> std::thread::JoinHandle<Option<CheckOutcome>> {
    let (parked, waits) = std::sync::mpsc::channel();
    *crate::index::lifecycle::ON_OPERATION_WAIT.lock() =
        Some(Box::new(move || parked.send(()).expect("told")));
    let builds = builds.clone();
    let waiter =
        std::thread::spawn(move || builds.wait_check(generation, Some(PATIENCE)).expect("wait"));
    waits.recv_timeout(PATIENCE).expect("it waits");
    waiter
}

/// A check cancelled as it reads, and another requested before its executor
/// noticed. The waiter of the first is told of the cancellation, and the
/// second one runs after it and repairs the copy. Bug prevented: the first
/// waiter read the record of the second check for its own.
#[test]
fn a_cancelled_check_followed_by_another_is_told_as_cancelled() {
    let (env, builds, def) = member_with_users();
    let generation = def.generation;
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    builds.request_check(def.id).expect("the first check");
    env.await_held_page();
    let first = waiting(&builds, generation);
    assert!(builds.cancel_check(generation).expect("cancel"));
    builds.request_check(def.id).expect("the second check");
    let second = waiting(&builds, generation);
    env.release_pages();

    let outcome = first.join().expect("the first waiter");
    assert_eq!(outcome, Some(CheckOutcome::Cancelled));
    let outcome = second.join().expect("the second waiter");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "the second check: {outcome:?}"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
}

/// Cancel the check of `def` and request another, with a waiter of its own.
fn cancel_and_request_again(
    builds: &IndexBuildService,
    def: &IndexDefinition,
) -> std::thread::JoinHandle<Option<CheckOutcome>> {
    assert!(builds.cancel_check(def.generation).expect("cancel"));
    builds.request_check(def.id).expect("the second check");
    waiting(builds, def.generation)
}

/// The first of two checks was cancelled, and the second found and repaired
/// the lost entry of `b@x`: their waiters are told so, each of its own.
fn assert_cancelled_then_repaired(
    env: &TestEnv,
    builds: &IndexBuildService,
    def: &IndexDefinition,
    first: std::thread::JoinHandle<Option<CheckOutcome>>,
    second: std::thread::JoinHandle<Option<CheckOutcome>>,
) {
    let first = first.join().expect("the first waiter");
    let second = second.join().expect("the second waiter");
    assert!(
        first == Some(CheckOutcome::Cancelled)
            && matches!(second, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "the first check: {first:?}, the second: {second:?}"
    );
    let record = await_settled(env, builds, def);
    assert_eq!(record.integrity, coordinode_modality::Integrity::Verified);
    assert_eq!(env.holders(def, "b@x"), vec![2], "repaired");
}

/// Leave `builds` one seat and take it: a check admitted now stays queued
/// until the returned sender is used.
fn occupy_the_only_seat(builds: &IndexBuildService) -> std::sync::mpsc::Sender<()> {
    builds.set_config(IndexBuildConfig {
        max_running: 1,
        ..builds.config()
    });
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (sits, sat) = std::sync::mpsc::channel();
    builds
        .run_local(
            GenerationId::from_raw(10_000),
            Box::new(move |_| {
                sits.send(()).expect("told");
                held.recv().expect("released");
                Ok(0)
            }),
        )
        .expect("take the only seat");
    sat.recv_timeout(PATIENCE).expect("the seat is taken");
    release
}

/// The latest check of `def` is admitted and no executor took it.
fn assert_queued(env: &TestEnv, def: &IndexDefinition) {
    let (record, _) = LocalIndexStore::new(&env.engine)
        .load_integrity(def.generation)
        .expect("read")
        .expect("a record");
    assert_eq!(
        record.check.map(|check| check.state),
        Some(coordinode_modality::CheckState::Accepted)
    );
}

/// A check cancelled while it is queued, and another requested before any
/// executor takes either. Bug prevented: both had one place in the queue, and
/// the waiter of the first was told what the second came to.
#[test]
fn a_check_cancelled_in_the_queue_is_told_apart_from_the_next() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    let release = occupy_the_only_seat(&builds);

    builds.request_check(def.id).expect("the first check");
    let first = waiting(&builds, def.generation);
    assert_queued(&env, &def);
    let second = cancel_and_request_again(&builds, &def);
    assert_queued(&env, &def);
    release.send(()).expect("free the seat");
    assert_cancelled_then_repaired(&env, &builds, &def, first, second);
}

/// Two cancellations chose the same queued check. One of them landed, and
/// another check was requested, before the second opened its move, which then
/// lost to the first. The second cancels nothing: the check it chose is no
/// longer there. Bug prevented: it read the record again and cancelled the
/// check that nobody had asked to cancel.
#[test]
fn a_cancellation_that_lost_to_another_leaves_the_next_check_alone() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    let release = occupy_the_only_seat(&builds);
    builds.request_check(def.id).expect("the first check");
    let first = waiting(&builds, def.generation);
    assert_queued(&env, &def);

    let landed = env.catalog_commits();
    let moves = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (hand, second) = std::sync::mpsc::channel();
    env.before_moves({
        let (builds, def, moves) = (builds.clone(), def.clone(), Arc::clone(&moves));
        move || {
            if moves.fetch_add(1, Ordering::AcqRel) == 0 {
                let waiter = cancel_and_request_again(&builds, &def);
                hand.send(waiter).expect("the test waits for it");
            }
            false
        }
    });
    let cancelled = builds.cancel_check(def.generation).expect("cancel");
    let opened = moves.load(Ordering::Acquire);
    // The hook holds the service, which holds the member.
    env.before_moves(|| true);
    assert_eq!(
        (cancelled, opened, env.catalog_commits() - landed),
        (false, 1, 2),
        "cancelled; moves it opened; commits, the other cancellation's and the request's"
    );
    assert_queued(&env, &def);

    release.send(()).expect("free the seat");
    let second = second.recv_timeout(PATIENCE).expect("requested");
    assert_cancelled_then_repaired(&env, &builds, &def, first, second);
}

/// Told that what the check came to is not known here, for another check was
/// admitted since.
fn assert_told_unknown(outcome: Option<CheckOutcome>) {
    assert!(
        matches!(&outcome, Some(CheckOutcome::Failed(reason))
            if reason.contains("another check was admitted")),
        "{outcome:?}"
    );
}

/// A check queued here is taken and verified by another service, which then
/// runs a second one, all before a seat is free here. The waiter here is told
/// that its outcome is unknown. Bug prevented: a check that verified the
/// generation was reported cancelled, though nobody cancelled it.
#[test]
fn a_queued_check_finished_elsewhere_before_another_is_not_told_as_cancelled() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    let release = occupy_the_only_seat(&builds);
    builds.request_check(def.id).expect("the first check");
    let first = waiting(&builds, def.generation);
    assert_queued(&env, &def);

    let elsewhere = service(&env);
    let run_there = |repairs: u64| {
        elsewhere.request_check(def.id).expect("take it there");
        let outcome = elsewhere
            .wait_check(def.generation, Some(PATIENCE))
            .expect("wait");
        assert!(
            matches!(outcome, Some(CheckOutcome::Verified { repaired, .. }) if repaired == repairs),
            "{outcome:?}"
        );
    };
    run_there(1);
    lose_entry(&env, &def, "a@x", 1);
    lose_entry(&env, &def, "b@x", 2);
    run_there(2);
    assert!(!first.is_finished(), "nothing here knows yet");

    release.send(()).expect("free the seat");
    assert_told_unknown(first.join().expect("the first waiter"));
}

/// The same with the check already reading its pages here, when another
/// member took it over, verified the generation and admitted the next.
#[test]
fn a_running_check_finished_elsewhere_before_another_is_not_told_as_cancelled() {
    let (env, builds, def) = member_with_users();
    // Only a repair commits a page the check can be held at.
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    builds.request_check(def.id).expect("the first check");
    env.await_held_page();
    let first = waiting(&builds, def.generation);

    write_elsewhere(&env, &def, |record| {
        record.check.as_mut().expect("running").state = coordinode_modality::CheckState::Done;
        record.integrity = coordinode_modality::Integrity::Verified;
        record.admit_check();
    });
    env.release_pages();
    assert_told_unknown(first.join().expect("the first waiter"));
}

/// A check whose failure the catalog did not take is shown running with the
/// reason its executor met, and the next check of the same index, running,
/// shows none. Bug prevented: the reason of the first was shown beside the
/// state of the second.
#[test]
fn a_failure_the_catalog_did_not_take_is_shown_for_its_own_check_only() {
    use coordinode_modality::CheckState;
    let (env, builds, def) = member_with_users();
    // The state the record holds, whichever executor runs it, and the failure.
    let shown = || {
        let mut checks = builds.checks().expect("checks").into_iter();
        let status = checks
            .find(|status| status.generation == def.generation)
            .expect("a record");
        let state = match status.record.check.expect("a check").state {
            CheckState::Accepted => "accepted",
            CheckState::Running { .. } => "running",
            CheckState::Done => "done",
            CheckState::Failed { .. } => "failed",
            CheckState::Cancelled => "cancelled",
        };
        (state, status.failure)
    };
    let hold_a_repair = || {
        lose_entry(&env, &def, "b@x", 2);
        env.hold_pages_after(0);
        builds.request_check(def.id).expect("check");
        env.await_held_page();
    };
    let outcome = || {
        builds
            .wait_check(def.generation, Some(PATIENCE))
            .expect("wait")
    };

    hold_a_repair();
    env.inject(Some(Fault::CatalogRefuses));
    env.release_pages();
    let Some(CheckOutcome::Failed(reason)) = outcome() else {
        panic!("the catalog took it");
    };
    assert!(reason.contains("the catalog takes nothing"), "{reason}");
    assert_eq!(shown(), ("running", Some(reason)));

    env.inject(None);
    assert_eq!(builds.cancel_check(def.generation), Ok(true));
    assert_eq!(shown(), ("cancelled", None));
    hold_a_repair();
    assert_eq!(shown(), ("running", None));
    env.release_pages();
    assert!(matches!(outcome(), Some(CheckOutcome::Verified { .. })));
    assert_eq!(shown(), ("done", None));
}

/// Change the integrity record of `def` as another member's commit does.
fn write_elsewhere(
    env: &TestEnv,
    def: &IndexDefinition,
    change: impl FnOnce(&mut coordinode_modality::IndexIntegrityRecord),
) {
    let store = LocalIndexStore::new(&env.engine);
    let stored = store.load_integrity(def.generation).expect("read");
    let version = stored.as_ref().map(|(_, version)| *version);
    let mut record = stored.map_or_else(
        || coordinode_modality::IndexIntegrityRecord::new(def.id, def.generation),
        |(record, _)| record,
    );
    change(&mut record);
    let mut txn = env.begin();
    store
        .put_integrity_txn(&mut txn, &record, version)
        .expect("stage");
    commit(&mut txn).expect("another member's commit");
}

/// A check cancelled right after its executor took it in the catalog and
/// before anything in this process knows it did, and another requested in the
/// same window. Bug prevented: the second was joined to the first, whose
/// cancellation its waiter was told.
#[test]
fn a_check_cancelled_as_it_is_taken_is_told_apart_from_the_next() {
    let (env, builds, def) = member_with_users();
    let generation = def.generation;
    lose_entry(&env, &def, "b@x", 2);
    let (hand, waiters) = std::sync::mpsc::channel();
    let (service, checked) = (builds.clone(), def.clone());
    env.after_catalog_commit(move |engine| {
        let taken = LocalIndexStore::new(engine)
            .load_integrity(generation)
            .expect("read")
            .and_then(|(record, _)| record.check)
            .is_some_and(|c| matches!(c.state, coordinode_modality::CheckState::Running { .. }));
        if taken {
            let first = waiting(&service, generation);
            let second = cancel_and_request_again(&service, &checked);
            hand.send((first, second)).expect("the test waits for them");
        }
        taken
    });
    builds.request_check(def.id).expect("the first check");
    let (first, second) = waiters.recv_timeout(PATIENCE).expect("the check is taken");
    assert_cancelled_then_repaired(&env, &builds, &def, first, second);
}

/// A check this member may not take is left to the member that leads, and by
/// the time its waiter here looks at the record another check is there,
/// verified. The waiter is told its own outcome is unknown. Bug prevented: it
/// took the verification of the other check for its own.
#[test]
fn a_waiter_is_not_told_the_outcome_of_a_check_run_elsewhere_later() {
    let (env, builds, def) = member_with_users();
    write_elsewhere(&env, &def, |record| {
        record.admit_check();
    });
    env.inject(Some(Fault::NotLeader));
    builds.resume_checks().expect("take it up");
    let deadline = std::time::Instant::now() + PATIENCE;
    while builds.checks().expect("checks")[0].running_here {
        assert!(std::time::Instant::now() < deadline, "it is not left");
        std::thread::sleep(Duration::from_millis(5));
    }

    write_elsewhere(&env, &def, |record| {
        record.check.as_mut().expect("admitted").state = coordinode_modality::CheckState::Cancelled;
        record.admit_check();
        record.check.as_mut().expect("admitted").state = coordinode_modality::CheckState::Done;
        record.integrity = coordinode_modality::Integrity::Verified;
    });
    let outcome = builds
        .wait_check(def.generation, Some(PATIENCE))
        .expect("wait");
    assert_told_unknown(outcome);
}

/// Two checks of one generation back to back, the second requested once the
/// first recorded its conclusion and before its executor handed it over. The
/// first one is asked for twice, the second time as it runs. Each waiter is
/// told the outcome of the check it waits for: the first one while
/// the second check still runs, and the second only once that check ends, a
/// wait too short for it ending without an outcome. Bug prevented: both read
/// one place per generation, so one took the other's outcome.
#[test]
fn waiters_of_two_checks_in_a_row_are_each_told_their_own_outcome() {
    let (env, builds, def) = member_with_users();
    let generation = def.generation;
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    builds.request_check(def.id).expect("the first check");
    env.await_held_page();
    let first_run = builds.awaited_check(generation).expect("a run");
    let first = waiting(&builds, generation);
    // Asked for again while it runs: the same check, joined.
    builds.request_check(def.id).expect("join the first check");
    let joined = waiting(&builds, generation);

    let (hand, second) = std::sync::mpsc::channel();
    let (member, again) = (Arc::downgrade(&env), builds.clone());
    let damaged = def.clone();
    once_concluded(&env, generation, move || {
        let member = member.upgrade().expect("the member runs the check");
        lose_entry(&member, &damaged, "a@x", 1);
        lose_entry(&member, &damaged, "b@x", 2);
        member.hold_pages_after(0);
        again.request_check(damaged.id).expect("the second check");
        let run = again.awaited_check(damaged.generation).expect("a run");
        let waiter = waiting(&again, damaged.generation);
        hand.send((run, waiter)).expect("the test waits for it");
    });
    env.release_pages();

    let (second_run, second) = second.recv_timeout(PATIENCE).expect("requested");
    let repaired_one = |outcome: &Option<CheckOutcome>| {
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. }))
    };
    let outcome = first.join().expect("the first waiter");
    assert!(repaired_one(&outcome), "the first check: {outcome:?}");
    let early = builds
        .wait_check(generation, Some(Duration::from_millis(50)))
        .expect("wait");
    assert_eq!(early, None, "the second check has not ended");
    assert!(!second.is_finished(), "told of a check that goes on");

    env.release_pages();
    let outcome = second.join().expect("the second waiter");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 2, .. })),
        "the second check: {outcome:?}"
    );
    let told = joined.join().expect("the waiter that joined");
    assert!(repaired_one(&told), "the first check, joined: {told:?}");
    // A waiter that wakes only now is told the same.
    assert!(repaired_one(&first_run()), "{:?}", first_run());
    assert_eq!(second_run(), outcome);
    let record = await_settled(&env, &builds, &def);
    assert_eq!(record.check.map(|check| check.repaired), Some(2));
    assert_eq!(env.holders(&def, "a@x"), vec![1]);
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
}

/// A mark found while a requested check has begun and read nothing yet is
/// answered by that check: no second one runs. The copy is trusted from that
/// conclusion on only, since the pass proves nothing of what an older
/// snapshot reads.
#[test]
fn a_mark_under_a_running_check_is_answered_by_it() {
    let (env, builds, def) = member_with_users();
    let member = Arc::downgrade(&env);
    let marker = builds.clone();
    let generation = def.generation;
    env.after_catalog_commit(move |engine| {
        let taken = LocalIndexStore::new(engine)
            .load_integrity(generation)
            .expect("read")
            .and_then(|(record, _)| record.check)
            .is_some_and(|check| {
                matches!(check.state, coordinode_modality::CheckState::Running { .. })
            });
        if taken {
            let member = member.upgrade().expect("the member runs the check");
            mark_and_admit(&member, &marker, generation);
        }
        taken
    });
    builds.request_check(def.id).expect("check");

    let record = await_settled(&env, &builds, &def);
    assert_eq!(record.integrity, coordinode_modality::Integrity::Verified);
    let check = record.check.expect("the check");
    assert_eq!((check.passes, check.repaired), (1, 0), "one pass, no other");
    let trusted_from = record.trusted_from.expect("trusted from the conclusion");
    assert!(!env.registry.is_suspect(generation), "it serves again");
    assert!(!env.registry.answers_at(generation, trusted_from - 1));
    assert!(env.registry.answers_at(generation, trusted_from));
}

/// Damage found after a check recorded its conclusion and before its
/// executor gave up its place is not covered by that check: the one its
/// report admits runs, repairs it, and only then the generation serves.
#[test]
fn damage_reported_as_a_check_concludes_is_checked() {
    let (env, builds, def) = member_with_users();
    let member = Arc::downgrade(&env);
    let reporter = builds.clone();
    let damaged = def.clone();
    once_concluded(&env, def.generation, move || {
        let member = member.upgrade().expect("the member runs the check");
        lose_entry(&member, &damaged, "b@x", 2);
        let tuple = coordinode_core::index::encoding::encode_tuple(&[Value::String("b@x".into())])
            .expect("tuple");
        member.registry.report_mismatch(
            &member.engine,
            &damaged,
            coordinode_modality::Mismatch::Missing {
                node: 2,
                valid_from: None,
                tuple,
            },
        );
        reporter.record_reports(member.registry.take_reports(Duration::ZERO));
    });
    builds.request_check(def.id).expect("check");

    let record = await_settled(&env, &builds, &def);
    assert_eq!(record.integrity, coordinode_modality::Integrity::Verified);
    assert_eq!(record.check.map(|check| check.repaired), Some(1));
    assert_eq!(env.holders(&def, "b@x"), vec![2], "repaired");
    assert!(!env.registry.is_suspect(def.generation), "it serves again");
}

/// Compact the catalog as a bottommost compaction does to records it keeps
/// no older version of, and check `def`'s record keeps its version: a
/// rewrite by storage is not a write.
fn settle_catalog(env: &TestEnv, def: &IndexDefinition) {
    use coordinode_storage::engine::partition::Partition::Schema;
    let version = || {
        LocalIndexStore::new(&env.engine)
            .definition_version(def.id)
            .expect("version")
    };
    let before = version();
    assert!(before.is_some_and(|v| v > 0), "the definition was written");
    env.engine.persist().expect("persist");
    // No time-travel window: only live snapshots hold versions back.
    env.engine.set_retention_window(Duration::ZERO);
    env.engine
        .major_compact(Schema)
        .expect("compact the catalog");
    assert_eq!(
        version(),
        before,
        "compaction keeps the definition's version"
    );
}

/// A check whose index's catalog is compacted while it runs repairs and
/// concludes: the unchanged definition keeps its version, so neither the
/// repair nor the check is refused.
#[test]
fn a_check_repairs_across_a_settled_definition_version() {
    let (env, builds, def) = member_with_users();
    lose_entry(&env, &def, "b@x", 2);
    env.hold_pages_after(0);
    let operation = builds.request_check(def.id).expect("check");
    env.await_held_page();
    settle_catalog(&env, &def);
    env.release_pages();
    let outcome = builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(CheckOutcome::Verified { repaired: 1, .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2], "repaired");
}

/// A build whose index's catalog is compacted while it runs publishes: the
/// unchanged definition keeps its version, so the build is neither
/// superseded nor refused its publication.
#[test]
fn a_build_publishes_across_a_settled_definition_version() {
    let env = env();
    env.put_user(1, "a@x");
    env.put_user(2, "b@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    env.hold_pages_after(0);
    let builds = service(&env);
    builds.submit(def.generation).expect("submit");
    env.await_held_page();
    settle_catalog(&env, &def);
    env.release_pages();
    assert!(
        matches!(
            builds.wait_here(def.generation),
            Some(IndexBuildOutcome::Published { .. })
        ),
        "published"
    );
    assert_eq!(env.holders(&def, "b@x"), vec![2]);
}

/// Fills a replacement from a peer's copy of the generation, as segment
/// transfer does between members: the peer's history imported at its own
/// seqnos.
struct PeerCopy {
    local: Arc<TestEnv>,
    peer: Arc<TestEnv>,
    prepared: core::sync::atomic::AtomicUsize,
    /// The peer's proof of its copy, as its history export carries it.
    proof: Option<Vec<u8>>,
}

impl IndexCopySource for PeerCopy {
    fn prepare(&self, generation: GenerationId) -> Result<Option<Vec<u8>>, String> {
        self.prepared
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let local = &self.local.engine;
        local
            .stage_generation(generation)
            .map_err(|e| e.to_string())?;
        let history = self
            .peer
            .engine
            .export_generation_history(generation)
            .map_err(|e| e.to_string())?;
        local
            .import_generation_history(generation, &history.entries)
            .map_err(|e| e.to_string())?;
        local
            .finish_generation_import(generation, history.covers_through, history.history_from)
            .map_err(|e| e.to_string())?;
        Ok(self.proof.clone())
    }
}

/// A member with users and a ready `email` index over them.
fn member_with_users() -> (Arc<TestEnv>, IndexBuildService, IndexDefinition) {
    let env = env();
    env.put_user(1, "a@x");
    env.put_user(2, "b@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    builds.submit(def.generation).expect("submit");
    assert!(matches!(
        builds.wait_here(def.generation),
        Some(IndexBuildOutcome::Published { .. })
    ));
    (env, builds, def)
}

/// A copy damaged on this member alone is replaced from a peer's copy of
/// the same generation: the replacement is guarded before it is published,
/// checked against this member's records, and only then serves; the
/// generation, its identity and every other copy stay as they were.
#[test]
fn a_copy_damaged_here_is_replaced_from_a_peer() {
    let (env, builds, def) = member_with_users();
    let (peer, _peer_builds, peer_def) = member_with_users();
    assert_eq!(peer_def.generation, def.generation, "one generation");
    let source = Arc::new(PeerCopy {
        local: Arc::clone(&env),
        peer: Arc::clone(&peer),
        prepared: core::sync::atomic::AtomicUsize::new(0),
        proof: None,
    });
    builds.set_copy_source(Arc::clone(&source) as Arc<dyn IndexCopySource>);
    env.inject(Some(Fault::NotLeader));
    let store = LocalIndexStore::new(&env.engine);
    let damaged = store.local_copy(def.generation).expect("a copy here");

    let tuple = coordinode_core::index::encoding::encode_tuple(&[Value::String("b@x".into())])
        .expect("tuple");
    env.engine
        .delete(
            coordinode_storage::engine::partition::Partition::Idx,
            &coordinode_core::index::encoding::encode_entry_key(def.generation, &tuple, 2),
        )
        .expect("lose b's entry here");
    mark_and_admit(&env, &builds, def.generation);
    await_local_check(&builds, def.generation);

    assert_eq!(
        source.prepared.load(core::sync::atomic::Ordering::Relaxed),
        1,
        "filled once from the peer"
    );
    let replaced = store.local_copy(def.generation).expect("a copy here");
    assert_eq!(replaced.generation, damaged.generation);
    assert_ne!(replaced.installation, damaged.installation, "a new copy");
    assert!(
        store.list_armed_here().expect("guards").contains(&replaced),
        "guarded before it serves"
    );
    assert!(
        !env.registry.is_suspect(def.generation),
        "checked: it serves"
    );
    assert!(store.list_unfit_here().expect("marks").is_empty());
    assert_eq!(env.holders(&def, "b@x"), vec![2], "b's entry is back");
    assert_eq!(env.holders(&def, "a@x"), vec![1]);
}

/// A replacement filled from a peer whose history carried the peer's proof
/// of its copy serves without a pass of its own over this member's records:
/// the proof qualifies it. The peer here holds a copy missing an entry that
/// nothing found, so the replacement is missing it too, which only a pass
/// would have shown; without the proof the pass shows it and the copy stays
/// unfit.
#[test]
fn a_replacement_proved_by_its_peer_needs_no_pass() {
    use coordinode_storage::engine::index_copies::IndexCopyQualifier as _;
    for proved in [true, false] {
        let (env, builds, def) = member_with_users();
        let (peer, _peer_builds, _) = member_with_users();
        lose_entry(&peer, &def, "b@x", 2);
        let peer_registry = Arc::new(crate::index::IndexRegistry::new());
        peer_registry.load_all(&peer.engine).expect("load");
        let proof = crate::index::transfer::CopyQualifier::new(peer_registry)
            .copy_proof(&peer.engine, def.generation.as_raw())
            .expect("proof")
            .map(|(bytes, _)| bytes);
        assert!(proof.is_some(), "the peer's build proved its copy");
        builds.set_copy_source(Arc::new(PeerCopy {
            local: Arc::clone(&env),
            peer: Arc::clone(&peer),
            prepared: core::sync::atomic::AtomicUsize::new(0),
            proof: proved.then_some(proof).flatten(),
        }) as Arc<dyn IndexCopySource>);
        env.inject(Some(Fault::NotLeader));
        lose_entry(&env, &def, "a@x", 1);
        mark_and_admit(&env, &builds, def.generation);
        await_local_check(&builds, def.generation);
        if proved {
            assert!(
                !env.registry.is_suspect(def.generation),
                "the peer's proof qualifies the replacement"
            );
            assert!(
                env.holders(&def, "b@x").is_empty(),
                "no pass read it: the peer's undetected loss came along"
            );
        } else {
            assert!(
                env.registry.is_suspect(def.generation),
                "without a proof the pass finds the loss and the copy stays unfit"
            );
        }
    }
}

/// A shutdown stops a build waiting for older transactions without waiting
/// them out and returns once its executor has ended: the build keeps its
/// running record, nothing new starts on the stopped service, and a service
/// started afterwards, as the next process opening the storage, finishes it.
#[test]
fn a_shutdown_stops_a_held_build_and_the_next_service_finishes_it() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);
    builds.submit(def.generation).expect("submit");
    await_running(&env, &def, None);

    let started = std::time::Instant::now();
    builds.shutdown();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "waited out the older transaction: {:?}",
        started.elapsed()
    );
    assert!(matches!(
        env.record(&def).expect("record").state,
        BuildState::Running { .. }
    ));
    assert!(builds.submit(def.generation).is_err(), "stopped for good");
    drop(older);

    let next = service(&env);
    assert_eq!(next.resume().expect("resume"), [def.generation]);
    let outcome = next.wait(def.generation, None).expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "a@x"), [1]);
}

/// Two executors of one build (a process that took it and the one that
/// took it over, as after a leader change) cannot both finish it: the
/// index is published once and holds each entry once.
#[test]
fn a_build_taken_over_is_finished_once() {
    let env = env();
    env.put_user(1, "a@x");
    env.put_user(2, "b@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let first = service(&env);
    let second = service(&env);
    let older = older_transaction(&env);

    first.submit(def.generation).expect("first takes it");
    let taken = await_running(&env, &def, None);
    second.submit(def.generation).expect("second takes it over");
    await_running(&env, &def, Some(taken));
    drop(older);
    let a = first.wait(def.generation, None).expect("first wait");
    let b = second.wait(def.generation, None).expect("second wait");

    let published = [&a, &b]
        .iter()
        .filter(|o| matches!(o, Some(IndexBuildOutcome::Published { indexed: Some(_) })))
        .count();
    assert_eq!(published, 1, "exactly one executor published: {a:?} {b:?}");
    assert_eq!(
        env.record(&def).expect("record").state,
        BuildState::Published
    );
    assert_eq!(env.stored(&def).expect("defined").state, IndexState::Ready);
    assert_eq!(env.holders(&def, "a@x"), [1]);
    assert_eq!(env.holders(&def, "b@x"), [2]);
}

/// A build a member runs for itself reports its outcome to waiters like any
/// other: the records it indexed, or why it failed.
#[test]
fn a_local_build_reports_its_outcome() {
    let env = env();
    let builds = service(&env);
    let (ok, failed) = (GenerationId::from_raw(10), GenerationId::from_raw(11));

    builds
        .run_local(ok, Box::new(|_| Ok(5)))
        .expect("run local");
    builds
        .run_local(
            failed,
            Box::new(|_| Err(BuildError::Other("no texts".into()))),
        )
        .expect("run local");

    assert!(matches!(
        builds.wait(ok, None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(5) })
    ));
    assert!(matches!(
        builds.wait(failed, None).expect("wait"),
        Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) if reason == "no texts"
    ));
}

/// Builds a member runs for itself take seats like the others: with one
/// seat, a second build waits until the first has finished.
#[test]
fn local_builds_take_seats() {
    let env = env();
    let builds = env.service(1);
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (first, second) = (GenerationId::from_raw(10), GenerationId::from_raw(11));

    builds
        .run_local(
            first,
            Box::new(move |_| {
                held.recv().expect("released");
                Ok(1)
            }),
        )
        .expect("run first");
    // The executors are threads: the second could take the seat first.
    await_phase(&builds, first, BuildPhase::Indexing { indexed: None });
    builds
        .run_local(second, Box::new(|_| Ok(2)))
        .expect("run second");

    assert!(
        builds
            .wait(second, Some(Duration::from_millis(200)))
            .expect("wait")
            .is_none(),
        "the second build waits for the seat the first holds"
    );
    release.send(()).expect("release");
    assert!(matches!(
        builds.wait(second, None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(2) })
    ));
    assert!(matches!(
        builds.wait(first, None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(1) })
    ));
}

/// Wait until inspection shows the build of `generation` in `phase`.
fn await_phase(builds: &IndexBuildService, generation: GenerationId, phase: BuildPhase) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let status = builds.builds().expect("inspect");
        if status
            .iter()
            .any(|s| s.generation == generation && s.phase == Some(phase))
        {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "never {phase:?}: {status:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Inspection shows a build that waits for a seat as waiting, beside the
/// build holding the seat, and a finished build with no phase.
#[test]
fn a_build_without_a_seat_shows_it_waits_for_one() {
    let env = env();
    let builds = env.service(1);
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (first, second) = (GenerationId::from_raw(10), GenerationId::from_raw(11));
    builds
        .run_local(
            first,
            Box::new(move |_| {
                held.recv().expect("released");
                Ok(1)
            }),
        )
        .expect("run first");
    await_phase(&builds, first, BuildPhase::Indexing { indexed: None });
    builds
        .run_local(second, Box::new(|_| Ok(2)))
        .expect("run second");

    await_phase(&builds, second, BuildPhase::AwaitingSeat);
    release.send(()).expect("release");
    builds.wait(second, None).expect("wait");
    builds.wait(first, None).expect("wait");

    assert!(
        builds.builds().expect("inspect").is_empty(),
        "member builds keep no record, and finished ones no phase"
    );
}

/// A key-shaped build waiting for a transaction older than its index shows
/// that wait; once published, its record remains and its phase is gone.
#[test]
fn a_build_behind_an_older_transaction_shows_the_wait() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);

    builds.submit(def.generation).expect("submit");
    await_phase(
        &builds,
        def.generation,
        BuildPhase::AwaitingOlderTransactions,
    );
    let status = builds.builds().expect("inspect");
    let running = status
        .iter()
        .find(|s| s.generation == def.generation)
        .expect("listed");
    assert!(
        matches!(
            running.record.as_ref().map(|r| &r.state),
            Some(BuildState::Running { .. })
        ),
        "{running:?}"
    );

    drop(older);
    builds.wait(def.generation, None).expect("wait");
    let status = builds.builds().expect("inspect");
    assert_eq!(status.len(), 1, "{status:?}");
    assert_eq!(status[0].phase, None);
    assert_eq!(
        status[0].record.as_ref().map(|r| &r.state),
        Some(&BuildState::Published)
    );
}

/// A build the catalog has no record of, a member's own, is listed among the
/// recorded ones by its generation, before the last of them and after it
/// alike, and a recorded one shows its record and where it stands. A list
/// cut short by its reader shows nothing past that.
#[test]
fn builds_without_a_record_are_listed_among_the_recorded_ones() {
    let env = env();
    let index = |name: &str| IndexDescriptor::btree(name, "User", "email");
    let first = env.admit(index("first"), BuildFailure::Withdraw).generation;
    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    let unrecorded = store
        .publish_definition_txn(&mut txn, index("unrecorded"))
        .expect("publish")
        .generation;
    commit(&mut txn).expect("commit publication");
    let last = env.admit(index("last"), BuildFailure::Withdraw).generation;
    let beyond = GenerationId::from_raw(last.as_raw() + 1_000);
    assert!(first < unrecorded && unrecorded < last);
    let builds = service(&env);
    let seat = BuildPhase::AwaitingSeat;
    builds
        .shared
        .phases
        .lock()
        .extend([unrecorded, last, beyond].map(|generation| (generation, seat)));

    let listed = builds.builds().expect("inspect");
    let shown: Vec<_> = listed
        .iter()
        .map(|status| {
            let name = status.index.as_ref().and_then(|i| i.name.as_deref());
            (
                status.generation,
                status.record.is_some(),
                status.phase,
                name,
            )
        })
        .collect();
    assert_eq!(
        shown,
        [
            (first, true, None, Some("first")),
            (unrecorded, false, Some(seat), None),
            (last, true, Some(seat), Some("last")),
            (beyond, false, Some(seat), None),
        ]
    );

    let budget = QueryBudget::new(1 << 20);
    let mut seen = Vec::new();
    let stopped = builds.visit_builds(&budget.empty_charge(), |status| {
        seen.push(status.generation);
        if status.generation == unrecorded {
            return Err(StoreError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ));
        }
        Ok(())
    });
    assert!(
        matches!(
            stopped,
            Err(StoreError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled
            ))
        ),
        "{stopped:?}"
    );
    assert_eq!(seen, [first, unrecorded]);
    assert_eq!(budget.memory_used(), 0, "a list cut short kept a charge");
}

/// The name of an index is paid for before its definition is decoded,
/// whether its build or its check is listed or asked for alone: a long name
/// is refused where only the short record fits, leaving nothing charged,
/// and shown where there is room for it. Bug prevented: only the record was
/// charged, and the definition decoded and its name copied beside it unpaid.
#[test]
fn a_long_index_name_is_paid_for_before_it_is_read() {
    const NAME: usize = 16 << 10;
    let env = env();
    env.put_user(1, "a@x");
    let name = "n".repeat(NAME);
    let def = env.admit(
        IndexDescriptor::btree(name.as_str(), "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    builds.submit(def.generation).expect("submit");
    builds.wait(def.generation, None).expect("build");
    let operation = builds.request_check(def.id).expect("check");
    builds
        .wait_check(operation, Some(Duration::from_secs(30)))
        .expect("wait")
        .expect("checked");

    type Read<'r> = &'r dyn Fn(&mut MemoryCharge<'_>) -> Result<Option<BuildIndex>, StoreError>;
    let build_listed: Read<'_> = &|within| {
        let mut index = None;
        builds.visit_builds(within, |status| {
            index = status.index;
            Ok::<_, StoreError>(())
        })?;
        Ok(index)
    };
    let build_alone: Read<'_> = &|held| {
        let status = builds.status_within(def.generation, Duration::ZERO, held)?;
        Ok(status.and_then(|status| status.index))
    };
    let check_listed: Read<'_> = &|within| {
        let mut index = None;
        builds.visit_checks(within, |status| {
            index = status.index;
            Ok::<_, StoreError>(())
        })?;
        Ok(index)
    };
    let check_alone: Read<'_> = &|held| {
        let status = builds.check_status_within(def.generation, held)?;
        Ok(status.and_then(|status| status.index))
    };
    for (what, read) in [
        ("builds listed", build_listed),
        ("build alone", build_alone),
        ("checks listed", check_listed),
        ("check alone", check_alone),
    ] {
        let short = QueryBudget::new(NAME as u64);
        let refused = read(&mut short.empty_charge());
        assert!(
            matches!(
                refused,
                Err(StoreError::Budget(
                    coordinode_core::budget::BudgetStop::Memory { .. }
                ))
            ),
            "{what}: {refused:?}"
        );
        assert!(
            short.memory_peak() > 0,
            "{what}: refused at the record, not at the name"
        );
        assert_eq!(short.memory_used(), 0, "{what}: a refusal kept a charge");

        let ample = QueryBudget::new(8 * NAME as u64);
        let index = read(&mut ample.empty_charge())
            .expect(what)
            .expect("the index is named");
        assert_eq!(index.name.as_deref(), Some(name.as_str()), "{what}");
        assert!(ample.memory_peak() > NAME as u64, "{what}: the name unpaid");
        assert_eq!(ample.memory_used(), 0, "{what}: a charge was kept");
    }
}

/// A backfill that outwaits the configured wait for older transactions
/// fails its build, and the new index is withdrawn.
#[test]
fn a_build_outwaited_by_an_older_transaction_fails() {
    let env = env();
    let [node_tree, _] = coordinode_modality::LocalNodeStore::row_trees(&env.engine);
    env.put_user(1, "a@x");
    // A commit in flight below the index's publication to the build's end,
    // whose effects are not known: every move of the build reads below it.
    let (_, unknown) = env
        .engine
        .pending_commits()
        .admit_allocated(
            || env.oracle.as_ref().expect("an oracle").next().as_raw(),
            vec![(node_tree, b"unknown".to_vec())],
            Vec::new(),
            None,
        )
        .expect("hold a commit of unknown effects");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = env.service_with(IndexBuildConfig {
        max_running: 1,
        older_transactions_wait: Duration::from_millis(50),
        ..IndexBuildConfig::default()
    });
    let older = older_transaction(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");
    drop(older);
    drop(unknown);

    assert!(
        matches!(
            &outcome,
            Some(IndexBuildOutcome::Failed(BuildError::Other(reason)))
                if reason.contains("still open")
        ),
        "{outcome:?}"
    );
    assert!(env.stored(&def).is_none(), "the new index is withdrawn");
    // Its name goes with it, though the withdrawal read below the binding.
    assert_eq!(
        LocalIndexStore::new(&env.engine)
            .resolve_name("user_email")
            .expect("resolve"),
        None,
        "the withdrawn index kept its name"
    );
}

/// A commit of unknown effects in flight, held by a thread of its own until
/// told to end: a write after it lands above it, so no view a fold takes
/// holds that write until the commit ends.
struct Held {
    end: std::sync::mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl Held {
    fn start(env: &Arc<TestEnv>) -> Self {
        let env = Arc::clone(env);
        let (end, ended) = std::sync::mpsc::channel();
        let (admitted, admission) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let (_, held) = env
                .engine
                .pending_commits()
                .admit_allocated(
                    || env.oracle.as_ref().expect("an oracle").next().as_raw(),
                    Vec::new(),
                    Vec::new(),
                    None,
                )
                .expect("hold a commit of unknown effects");
            admitted.send(()).expect("the test waits for it");
            // A test that failed ends it too.
            ended.recv().unwrap_or_default();
            drop(held);
        });
        admission.recv().expect("the commit is admitted");
        Self { end, thread }
    }

    fn end(self) {
        self.end.send(()).expect("the holder waits");
        self.thread.join().expect("the holder ends");
    }
}

/// A change of what a type implies with its parts proposed in the label
/// lookup and its certification accepted.
struct Concluding {
    operation: GenerationId,
    lookup: coordinode_modality::IndexId,
    env: Arc<TestEnv>,
}

impl Concluding {
    fn over(env: &Arc<TestEnv>) -> Self {
        use coordinode_modality::LabelCertificationRecord;

        let store = LocalIndexStore::new(&env.engine);
        let label = env.label_id("Probe");
        let mut txn = env.begin();
        let lookup = store
            .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
            .expect("publish the lookup")
            .expect("a lookup");
        commit(&mut txn).expect("commit the lookup");
        drop(txn);
        let mut txn = env.begin();
        let operation = store.allocate_generation_txn(&mut txn).expect("operation");
        crate::index::reconcile::propose_parts_txn(
            &env.engine,
            &mut txn,
            operation,
            &[(label, "Probe".to_string())],
            &crate::index::overlap::ChangeScope::default(),
        )
        .expect("propose the parts");
        store
            .put_certification_txn(
                &mut txn,
                &LabelCertificationRecord::accepted(operation, vec!["Probe".to_string()]),
                None,
            )
            .expect("accept the certification");
        commit(&mut txn).expect("commit the change");
        Self {
            operation,
            lookup: lookup.id,
            env: Arc::clone(env),
        }
    }

    fn parts(&self) -> Vec<coordinode_modality::SelectionPart> {
        LocalIndexStore::new(&self.env.engine)
            .load_definition(self.lookup)
            .expect("load")
            .expect("the lookup")
            .selection
    }

    /// Both parts are there, withdrawn: concluded and not folded.
    fn assert_unfolded(&self) {
        let parts = self.parts();
        assert_eq!(parts.len(), 2, "{parts:?}");
        assert!(
            parts
                .iter()
                .all(|p| p.state == coordinode_modality::PartState::Withdrawn),
            "{parts:?}"
        );
    }

    /// End the commit in flight; the parts go with nothing else asked.
    fn assert_folds_once_ended(&self, held: Held) {
        held.end();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.parts().is_empty() {
            assert!(
                Instant::now() < deadline,
                "left with no commit in flight: {:?}",
                self.parts()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// A certification answers and gives its seat back as soon as it concluded:
/// with one build running at once and the fold of its parts held back by a
/// commit in flight, its outcome is there and an unrelated build runs. The
/// parts are folded once the commit ends, with nothing else asked.
/// Bug prevented: the parts were left for a call nobody makes.
#[test]
fn a_certification_leaves_its_seat_before_its_parts_are_folded() {
    const PATIENCE: Option<Duration> = Some(Duration::from_secs(20));

    let env = env();
    let change = Concluding::over(&env);
    let builds = env.service_with(IndexBuildConfig {
        max_running: 1,
        ..IndexBuildConfig::default()
    });
    // Above the record the executor took and below the write concluding it.
    let (hold, held) = std::sync::mpsc::channel();
    let holding = Arc::clone(&env);
    *AFTER_PROOF.lock() = Some(Box::new(move || {
        hold.send(Held::start(&holding)).expect("the test takes it");
    }));

    builds
        .submit_certification(change.operation)
        .expect("submit");
    let concluded = builds.wait(change.operation, PATIENCE).expect("wait");
    // No candidate is published for it, so it withdraws the parts.
    assert!(
        matches!(&concluded, Some(IndexBuildOutcome::Failed(BuildError::Other(why)))
            if why.contains("no longer published")),
        "{concluded:?}"
    );
    let held = held.recv().expect("the commit in flight");
    change.assert_unfolded();
    let unrelated = GenerationId::from_raw(9_000);
    builds
        .run_local(unrelated, Box::new(|_| Ok(0)))
        .expect("submit an unrelated build");
    let ran = builds.wait(unrelated, PATIENCE).expect("wait");
    assert!(
        matches!(ran, Some(IndexBuildOutcome::Published { .. })),
        "{ran:?}"
    );
    change.assert_unfolded();

    change.assert_folds_once_ended(held);
    builds.shutdown();
}

/// A certification whose last move meets its label's binding ahead of the
/// revision it names, as while the commit writing both is being applied,
/// makes the move again and ends as it was asked to: its candidate goes in
/// force once, on that revision, with nothing published anew.
/// Bug prevented: the conflict of the unfinished read ended the
/// certification as failed, with its candidate left in the schema.
// A commit half applied is written as the store's records: no store writes one.
#[allow(clippy::disallowed_types)]
#[test]
fn a_certification_outlasts_a_commit_still_being_applied() {
    use coordinode_core::schema::definition::{
        LabelCandidate, LabelSchema, SchemaMode, encode_label_current_revision_key,
        encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::LabelBinding;
    use coordinode_modality::{LabelCertificationRecord, LocalSchemaStore, SchemaStore as _};
    use coordinode_storage::engine::partition::Partition;
    use core::sync::atomic::{AtomicUsize, Ordering};

    let env = env();
    let store = LocalIndexStore::new(&env.engine);
    let schemas = LocalSchemaStore::new(&env.engine);
    env.label_id("Task");
    let mut txn = env.begin();
    let operation = store.allocate_generation_txn(&mut txn).expect("operation");
    let mut published = LabelSchema::new_node_id("Task");
    published.set_mode(SchemaMode::Flexible);
    published.schema_revision = 1;
    published.set_candidate(LabelCandidate {
        properties: std::collections::BTreeMap::new(),
        mode: SchemaMode::Strict,
        implies: None,
        operation,
    });
    schemas
        .publish_candidate_txn(&mut txn, &published)
        .expect("publish the candidate");
    store
        .put_certification_txn(
            &mut txn,
            &LabelCertificationRecord::accepted(operation, vec!["Task".to_string()]),
            None,
        )
        .expect("accept the certification");
    commit(&mut txn).expect("commit the change");
    drop(txn);

    // Between the proof and the last move, another commit begins to apply:
    // the binding names revision 2, whose body follows once the first move
    // was given up.
    let moves = Arc::new(AtomicUsize::new(0));
    let landed = Arc::new(AtomicUsize::new(0));
    let (applying, seen, landed_before) =
        (Arc::clone(&env), Arc::clone(&moves), Arc::clone(&landed));
    let mut next = published.clone();
    next.schema_revision = 2;
    *AFTER_PROOF.lock() = Some(Box::new(move || {
        let mut held = Some(Held::start(&applying));
        let pointer = encode_label_current_revision_key("Task");
        let stored = applying
            .engine
            .get(Partition::Schema, &pointer)
            .expect("read")
            .expect("bound");
        let binding = LabelBinding {
            revision: 2,
            ..LabelBinding::decode(&stored).expect("a binding")
        };
        applying
            .engine
            .put(Partition::Schema, &pointer, &binding.encode())
            .expect("the binding");
        landed_before.store(applying.catalog_commits(), Ordering::Release);
        let member = Arc::downgrade(&applying);
        applying.before_moves(move || {
            if seen.fetch_add(1, Ordering::AcqRel) == 0 {
                return false;
            }
            let member = member.upgrade().expect("the member runs the move");
            assert_eq!(
                member.catalog_commits(),
                landed_before.load(Ordering::Acquire),
                "the first move landed"
            );
            member
                .engine
                .put(
                    Partition::Schema,
                    &encode_label_schema_key(binding.id, 2),
                    &next.to_msgpack().expect("encode"),
                )
                .expect("the body");
            held.take().expect("still applying").end();
            true
        });
    }));

    let builds = service(&env);
    builds.submit_certification(operation).expect("submit");
    let concluded = builds
        .wait(operation, Some(Duration::from_secs(20)))
        .expect("wait");
    assert!(
        matches!(concluded, Some(IndexBuildOutcome::Published { .. })),
        "{concluded:?}"
    );
    assert!(
        moves.load(Ordering::Acquire) >= 2,
        "the move was made again"
    );
    assert_eq!(
        env.catalog_commits(),
        landed.load(Ordering::Acquire) + 1,
        "one move landed"
    );
    let in_force = schemas.load_label("Task").expect("read").expect("declared");
    assert_eq!(in_force.schema_revision, 3, "on the revision being applied");
    assert_eq!(in_force.mode, SchemaMode::Strict);
    assert!(in_force.candidate().is_none());
    let (record, _) = store
        .load_certification(operation)
        .expect("load")
        .expect("the certification");
    assert_eq!(record.state, BuildState::Published);
    builds.shutdown();
}

/// A cancellation whose parts a commit in flight holds back past the
/// configured wait says they are not folded, with the change cancelled and
/// its parts whole; they are folded once the commit ends.
/// Bug prevented: it answered as if they were folded.
#[test]
fn a_cancellation_does_not_claim_a_fold_it_outwaited() {
    let env = env();
    let change = Concluding::over(&env);
    let held = Held::start(&env);
    let builds = env.service_with(IndexBuildConfig {
        older_transactions_wait: Duration::from_millis(50),
        ..IndexBuildConfig::default()
    });

    let answered = builds.cancel(change.operation);
    assert!(
        matches!(&answered, Err(why) if why.contains("not folded")),
        "{answered:?}"
    );
    let (record, _) = LocalIndexStore::new(&env.engine)
        .load_certification(change.operation)
        .expect("load")
        .expect("the certification");
    assert_eq!(record.state, BuildState::Cancelled);
    change.assert_unfolded();

    change.assert_folds_once_ended(held);
    builds.shutdown();
}

/// A cancellation answers for its own parts: they are folded, and the pass
/// that folded them ends with an error of what it went on to.
/// Bug prevented: the answer was the whole pass's, so a cancellation done in
/// full was reported as not folded.
#[test]
fn a_cancellation_answers_for_its_own_parts_only() {
    let env = env();
    let change = Concluding::over(&env);
    let builds = env.service_with(IndexBuildConfig {
        fold_page: 1,
        ..IndexBuildConfig::default()
    });
    let mut own = 2;
    *AFTER_FOLD_STEP.lock() = Some(Box::new(move |emptied| {
        own -= u32::from(emptied);
        own == 0
    }));

    let answered = builds.cancel(change.operation);
    *AFTER_FOLD_STEP.lock() = None;

    assert_eq!(answered, Ok(true));
    assert_eq!(change.parts(), []);
    builds.shutdown();
}

/// A cancellation answers once its own parts are folded, the pass that folded
/// them still going on.
/// Bug prevented: it waited for the end of the pass over every index, or
/// said its parts were not folded when that took longer than its wait.
#[test]
fn a_cancellation_does_not_wait_for_the_rest_of_the_pass() {
    let env = env();
    let change = Concluding::over(&env);
    let builds = env.service_with(IndexBuildConfig {
        older_transactions_wait: Duration::from_secs(2),
        fold_page: 1,
        ..IndexBuildConfig::default()
    });
    let (end, ended) = std::sync::mpsc::channel::<()>();
    let mut own = 2;
    *AFTER_FOLD_STEP.lock() = Some(Box::new(move |emptied| {
        own -= u32::from(emptied);
        if own == 0 {
            // The pass stands here until the test lets it go on, or ends.
            ended.recv().unwrap_or_default();
        }
        own == 0
    }));

    let answered = builds.cancel(change.operation);
    end.send(()).expect("the pass still stands");

    assert_eq!(answered, Ok(true));
    assert_eq!(change.parts(), []);
    builds.shutdown();
}

/// A wait past its end answers from a read as new as the fold's progress: one
/// that moved while the parts were read has them read again, once, so parts
/// folded meanwhile are not reported left, and a fold that keeps moving on
/// other parts does not hold the wait past its end.
/// Bug prevented: a change was refused over parts already folded, because the
/// deadline passed before they were read.
#[test]
fn a_wait_past_its_end_does_not_answer_from_a_stale_read() {
    let env = env();
    let change = Concluding::over(&env);
    let held = Held::start(&env);
    let builds = env.service_with(IndexBuildConfig {
        older_transactions_wait: Duration::from_millis(50),
        ..IndexBuildConfig::default()
    });
    let answered = builds.cancel(change.operation);
    assert!(answered.is_err(), "held back: {answered:?}");
    change.assert_unfolded();

    // (whether the parts are gone by the second read, the reads made)
    for (gone, reads) in [(true, 2), (false, 2)] {
        let read = std::cell::Cell::new(0);
        let left = builds
            .shared
            .await_parts_folded(
                &|_| {
                    // The fold moves on while the parts are being read.
                    read.set(read.get() + 1);
                    builds.shared.folding.moved_on();
                    !(gone && read.get() > 1)
                },
                Instant::now(),
                None,
            )
            .expect("read the catalog");
        assert_eq!(left.is_none(), gone, "{left:?}");
        // Asked for one part when it is left and for both when none is.
        assert_eq!(read.get(), if gone { reads + 1 } else { reads });
    }

    change.assert_folds_once_ended(held);
    builds.shutdown();
}

/// An open does not wait for the commit that holds back the parts a change
/// left before the last close: they are folded once it ends. A close
/// meanwhile ends the fold and leaves them whole for the next open.
#[test]
fn an_open_leaves_parts_held_back_to_the_background() {
    let env = env();
    let change = Concluding::over(&env);
    let held = Held::start(&env);
    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    let (mut lookup, version) = store
        .definition_versioned(change.lookup)
        .expect("load")
        .expect("the lookup");
    lookup.conclude_parts(change.operation, coordinode_modality::PartState::Withdrawn);
    store
        .expect_definition_txn(&mut txn, lookup.id, Some(version))
        .expect("condition");
    store
        .put_definition_txn(&mut txn, &lookup)
        .expect("conclude the parts");
    let (mut record, version) = store
        .load_certification(change.operation)
        .expect("load")
        .expect("the certification");
    record.state = BuildState::Cancelled;
    store
        .put_certification_txn(&mut txn, &record, Some(version))
        .expect("end the certification");
    commit(&mut txn).expect("commit the conclusion");
    drop(txn);

    let closed = service(&env);
    closed.resume().expect("open");
    change.assert_unfolded();
    closed.shutdown();
    change.assert_unfolded();

    let opened = service(&env);
    opened.resume().expect("open again");
    change.assert_unfolded();
    change.assert_folds_once_ended(held);
    opened.shutdown();
}

/// Raising the number of builds that run at once seats a waiting build
/// without waiting for a running one to finish.
#[test]
fn raising_the_seat_count_seats_a_waiting_build() {
    let env = env();
    let builds = env.service(1);
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (first, second) = (GenerationId::from_raw(10), GenerationId::from_raw(11));
    builds
        .run_local(
            first,
            Box::new(move |_| {
                held.recv().expect("released");
                Ok(1)
            }),
        )
        .expect("run first");
    await_phase(&builds, first, BuildPhase::Indexing { indexed: None });
    builds
        .run_local(second, Box::new(|_| Ok(2)))
        .expect("run second");
    await_phase(&builds, second, BuildPhase::AwaitingSeat);

    builds.set_config(IndexBuildConfig {
        max_running: 2,
        ..builds.config()
    });

    assert!(matches!(
        builds.wait(second, None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(2) })
    ));
    release.send(()).expect("release");
    builds.wait(first, None).expect("wait");
}

/// A seat count of zero is taken as one: builds still run.
#[test]
fn a_zero_seat_count_still_runs_builds() {
    let env = env();
    let builds = env.service(0);
    assert_eq!(builds.config().max_running, 1);
    builds
        .run_local(GenerationId::from_raw(10), Box::new(|_| Ok(1)))
        .expect("run");
    assert!(matches!(
        builds.wait(GenerationId::from_raw(10), None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(1) })
    ));
}

/// A member build that panics fails with the panic's message instead of
/// leaving its waiters hanging, and frees its seat.
#[test]
fn a_panicking_local_build_fails_and_frees_its_seat() {
    let env = env();
    let builds = env.service(1);
    let (bad, good) = (GenerationId::from_raw(10), GenerationId::from_raw(11));
    builds
        .run_local(bad, Box::new(|_| panic!("text tokenizer broke")))
        .expect("run");

    assert!(matches!(
        builds.wait(bad, None).expect("wait"),
        Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) if reason == "text tokenizer broke"
    ));
    builds.run_local(good, Box::new(|_| Ok(1))).expect("run");
    assert!(matches!(
        builds.wait(good, None).expect("wait"),
        Some(IndexBuildOutcome::Published { indexed: Some(1) })
    ));
}

/// A taken build that cannot go on settles its record failed, so the
/// catalog and the waiter agree and no later process resumes a build its
/// waiter was told had failed.
fn a_taken_build_that_breaks_settles_failed(fault: Fault, cause: &str) {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    env.inject(Some(fault));

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(
            &outcome,
            Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) if reason.contains(cause)
        ),
        "{outcome:?}"
    );
    assert!(
        matches!(
            env.record(&def).expect("record").state,
            BuildState::Failed { .. }
        ),
        "{:?}",
        env.record(&def)
    );
    assert!(env.stored(&def).is_none(), "the new index is withdrawn");
    env.inject(None);
    assert!(
        builds.resume().expect("resume").is_empty(),
        "nothing is left to resume"
    );
}

#[test]
fn a_build_whose_environment_fails_settles_failed() {
    a_taken_build_that_breaks_settles_failed(Fault::FieldsUnavailable, "field dictionary");
}

#[test]
fn a_build_that_panics_settles_failed() {
    a_taken_build_that_breaks_settles_failed(Fault::PanicOnPage, "page commit broke");
}

/// Cancelling a build the catalog has no record of cancels nothing, and a
/// waiter on it is told at once that no such build will finish rather than
/// waiting.
#[test]
fn cancelling_an_unknown_build_cancels_nothing() {
    let env = env();
    let builds = service(&env);
    assert!(!builds.cancel(GenerationId::from_raw(999)).expect("cancel"));
    assert!(matches!(
        builds
            .wait(GenerationId::from_raw(999), None)
            .expect("wait"),
        Some(IndexBuildOutcome::Cancelled)
    ));
}

/// An index dropped while its build runs takes the build with it: the drop
/// leaves the running build's record alone, the executor, its pages fenced
/// by the deleted definition, writes no entry, removes its record and ends
/// cancelled.
#[test]
fn an_index_dropped_during_its_build_ends_the_build() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);
    builds.submit(def.generation).expect("submit");
    await_running(&env, &def, None);

    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    store.delete_definition_txn(&mut txn, &def).expect("drop");
    store
        .delete_finished_builds_txn(&mut txn, def.id)
        .expect("drop finished builds");
    store.clear_txn(&mut txn, def.generation).expect("clear");
    commit(&mut txn).expect("commit drop");
    drop(txn);
    drop(older);
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
        "{outcome:?}"
    );
    assert!(env.record(&def).is_none());
    assert!(env.stored(&def).is_none());
    assert!(env.holders(&def, "a@x").is_empty(), "no page landed");
}

/// A build whose index was dropped before an executor took it ends
/// cancelled without writing anything, and its record is removed.
/// Create user `id` holding `email` while `def` is being built, as a write
/// does: its entries staged through the registry, and each unique value it
/// takes stated as a claim decided over the stored nodes past `covered`.
fn take_while_building(
    env: &TestEnv,
    def: &IndexDefinition,
    id: u64,
    email: &str,
    covered: Option<Vec<u8>>,
) -> Result<(), String> {
    use coordinode_core::index::derive::tuples;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, UncoveredSource};

    let fields = env.fields_now();
    let mut record = NodeRecord::new(env.label_id("User"));
    record.set(
        fields.lookup("email").expect("email field"),
        Value::String(email.into()),
    );
    let mut txn = env.begin();
    LocalNodeStore
        .put(&mut txn, 1, NodeId::from_raw(id), &record)
        .expect("put");
    let lookup = crate::index::registry::record_lookup(&record, &fields);
    let field_of = |name: &str| fields.lookup(name);
    let mut claims = Vec::new();
    env.registry
        .on_node_created(
            &env.engine,
            &mut txn,
            1,
            &crate::index::registry::NodeState {
                node_id: NodeId::from_raw(id),
                valid_from: None,
                label: "User",
                value_of: &lookup,
                carried: crate::index::registry::Carried::SETTLED,
            },
            &field_of,
            &mut claims,
        )
        .map_err(|e| e.to_string())?;
    let revision = txn.schema_generation();
    for claim in claims {
        for tuple in tuples(&claim.values).expect("one value") {
            txn.claim(Claim::new(
                ClaimScope::UniqueValue {
                    generation: def.generation,
                    tuple,
                },
                ClaimPredicate::UniqueHolder {
                    node: NodeId::from_raw(id),
                    uncovered: Some(std::sync::Arc::new(UncoveredSource {
                        shard_id: 1,
                        label: "User".into(),
                        interpretation: def.interpretation(&field_of),
                        covered_through: covered.clone(),
                        read_limit: 100_000,
                    })),
                    timeline: None,
                },
                revision,
            ));
        }
    }
    commit(&mut txn).map_err(|e| e.to_string())
}

/// A build whose namespace is dropped while it runs ends cancelled, at once,
/// for every waiter: the drop ended every build of the namespace, and its
/// records no longer tell how one stands. A waiter with no executor of its
/// own, which follows the build's record, is told so as well as the one
/// whose executor holds the build. Before, a waiter following the record
/// polled the dropped namespace's record until its wait ran out, and the
/// executor published the index into the dropped namespace.
#[test]
fn a_build_whose_namespace_is_dropped_ends_cancelled_at_once() {
    let base = TestEnv::open();
    let gone = base.engine.create_namespace("gone").expect("create");
    let engine = base.engine.deployment().engine(gone).expect("its engine");
    let env = TestEnv::over(Arc::new(engine), base.oracle.clone());
    let mut fields = FieldInterner::new();
    fields.intern("email");
    env.set_fields(&fields);
    for id in 1..=600 {
        env.put_user(id, &format!("u{id}@x"));
    }
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    env.hold_pages_after(1);
    builds.submit(def.generation).expect("submit");
    env.await_held_page();
    base.engine.drop_namespace("gone").expect("drop");

    let wait = |builds: &IndexBuildService, who: &str| {
        let asked = std::time::Instant::now();
        let outcome = builds
            .wait(def.generation, Some(Duration::from_secs(20)))
            .expect("wait");
        assert!(
            matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
            "{who}: {outcome:?}"
        );
        assert!(
            asked.elapsed() < Duration::from_secs(5),
            "{who} waited {:?} for a build of a dropped namespace",
            asked.elapsed()
        );
    };
    // Another member's service: it holds no executor of the build.
    wait(&service(&env), "the waiter following the record");
    env.release_pages();
    wait(&builds, "the waiter of the executor");
}

/// With the build stopped part way, the service tells the key its backfill
/// covered through. A value held by a node before that key is refused on
/// the entry the build committed; one held by a node after it, which has no
/// entry yet, is refused by the commit reading the uncovered nodes. A free
/// value is taken, and once the build ends the service tells no key.
#[test]
fn a_build_stopped_part_way_covers_some_owners_and_reads_the_rest() {
    let env = env();
    let total = 600;
    for id in 1..=total {
        env.put_user(id, &format!("u{id}@x"));
    }
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email").unique(),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    env.hold_pages_after(1);
    builds.submit(def.generation).expect("submit");
    env.await_held_page();

    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    let mut held = budget.empty_charge();
    let covered = builds
        .covered_through(def.generation, &mut held)
        .expect("charged")
        .expect("the first page is covered");
    assert_eq!(held.bytes(), covered.len() as u64, "the copy is charged");
    let key =
        |id: u64| coordinode_core::graph::node::encode_node_key(1, NodeId::from_raw(id)).to_vec();
    assert!(key(1) <= covered && covered < key(total), "{covered:?}");

    let early = take_while_building(&env, &def, 10_001, "u1@x", Some(covered.clone()))
        .expect_err("held by a covered node");
    assert!(early.contains("unique constraint violated"), "{early}");
    let late = take_while_building(
        &env,
        &def,
        10_002,
        &format!("u{total}@x"),
        Some(covered.clone()),
    )
    .expect_err("held by an uncovered node");
    assert!(late.contains(&format!("node {total}")), "{late}");
    take_while_building(&env, &def, 10_003, "free@x", Some(covered)).expect("free");

    env.release_pages();
    let outcome = builds.wait(def.generation, None).expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    assert_eq!(builds.covered_through(def.generation, &mut held), Ok(None));
    assert_eq!(env.holders(&def, "free@x"), vec![10_003]);
    assert_eq!(env.holders(&def, &format!("u{total}@x")), vec![total]);
}

/// The configuration is retuned and read while a build runs, here while it
/// waits for an older transaction: neither waits for the build.
#[test]
fn the_config_is_retuned_and_read_while_a_build_runs() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let older = older_transaction(&env);
    builds.submit(def.generation).expect("submit");
    await_phase(
        &builds,
        def.generation,
        BuildPhase::AwaitingOlderTransactions,
    );

    let (done, retuned) = std::sync::mpsc::channel();
    let tuner = builds.clone();
    std::thread::spawn(move || {
        tuner.set_config(IndexBuildConfig {
            unique_admission_read_limit: 7,
            ..tuner.config()
        });
        done.send(tuner.config().unique_admission_read_limit)
            .expect("report");
    });
    let read = retuned
        .recv_timeout(Duration::from_secs(5))
        .expect("the retune waited for the build");
    assert_eq!(read, 7);

    drop(older);
    builds.wait(def.generation, None).expect("wait");
}

#[test]
fn a_build_of_a_dropped_index_is_cancelled() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    store.delete_definition_txn(&mut txn, &def).expect("drop");
    commit(&mut txn).expect("commit drop");
    drop(txn);

    let builds = service(&env);
    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
        "{outcome:?}"
    );
    assert!(env.record(&def).is_none());
    assert!(env.holders(&def, "a@x").is_empty());
}

// ── ON DUPLICATE RENAME ──────────────────────────────────────────────

/// Admit a build of a new unique index on `:User(email)` that repairs the
/// duplicates it meets by renaming `email`.
fn admit_repairing(env: &TestEnv) -> IndexDefinition {
    let store = LocalIndexStore::new(&env.engine);
    let mut descriptor = IndexDescriptor::btree("user_email", "User", "email").unique();
    descriptor.state = IndexState::Building {
        written: 0,
        estimated_total: 0,
    };
    let mut txn = env.begin();
    let def = store
        .publish_definition_txn(&mut txn, descriptor)
        .expect("publish");
    store
        .put_build_txn(
            &mut txn,
            &IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Withdraw).repairing(
                Some(DuplicateRepair {
                    property: "email".into(),
                    issuer: None,
                }),
            ),
            None,
        )
        .expect("admit build");
    commit(&mut txn).expect("commit publication");
    env.registry
        .register_published(&env.engine, def.id)
        .expect("register");
    def
}

/// The email node `id` holds now.
fn email_of(env: &TestEnv, id: u64) -> Option<Value> {
    let field = env.fields_now().lookup("email").expect("email field");
    let txn = env.begin();
    LocalNodeStore
        .get(&txn, 1, NodeId::from_raw(id))
        .expect("read node")
        .and_then(|record| record.get(field).cloned())
}

/// A build allowed to rename meets a value two stored nodes hold: the node
/// it reaches second gets the value plus a suffix, the build publishes the
/// index with every node, and the repair is recorded with the old and the
/// new value. The first holder and the other nodes are untouched.
#[test]
fn a_repairing_build_renames_the_second_holder_and_publishes() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    env.put_user(3, "other@x");
    let def = admit_repairing(&env);
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(
            outcome,
            Some(IndexBuildOutcome::Published { indexed: Some(3) })
        ),
        "{outcome:?}"
    );
    assert_eq!(env.holders(&def, "same@x"), [1]);
    assert_eq!(env.holders(&def, "other@x"), [3]);
    let Some(Value::String(renamed)) = email_of(&env, 2) else {
        panic!("node 2 keeps a string");
    };
    assert!(
        renamed.starts_with("same@x_") && renamed.len() == "same@x_".len() + 8,
        "{renamed}"
    );
    assert_eq!(env.holders(&def, &renamed), [2]);
    let record = env.record(&def).expect("record");
    assert_eq!(record.repaired, 1);
    let repairs = LocalIndexStore::new(&env.engine)
        .list_repairs(def.generation)
        .expect("repairs");
    assert_eq!(
        repairs,
        [DuplicateRepairRecord {
            generation: def.generation,
            node: 2,
            property: "email".into(),
            old: "same@x".into(),
            new: renamed,
        }]
    );
}

/// A repair commits on its own, before the build ends: it is visible while
/// the build still runs, and a cancellation of the build afterwards keeps
/// it, with its record, while the index itself is withdrawn.
#[test]
fn a_repair_is_visible_before_the_build_ends_and_survives_its_cancellation() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    let def = admit_repairing(&env);
    let builds = service(&env);
    env.hold_pages_after(0);

    builds.submit(def.generation).expect("submit");
    env.await_held_page();
    let Some(Value::String(renamed)) = email_of(&env, 2) else {
        panic!("node 2 keeps a string");
    };
    assert_ne!(renamed, "same@x", "repaired while the build runs");
    assert_eq!(env.record(&def).expect("record").repaired, 1);

    assert!(builds.cancel(def.generation).expect("cancel"));
    env.release_pages();
    let outcome = builds.wait(def.generation, None).expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
        "{outcome:?}"
    );
    assert!(env.stored(&def).is_none(), "the index is withdrawn");
    assert_eq!(email_of(&env, 2), Some(Value::String(renamed.clone())));
    assert_eq!(email_of(&env, 1), Some(Value::String("same@x".into())));
    let repairs = LocalIndexStore::new(&env.engine)
        .list_repairs(def.generation)
        .expect("repairs");
    assert_eq!(repairs.len(), 1);
    assert_eq!(repairs[0].new, renamed);
}

/// A duplicate value a suffix cannot be appended to fails the build: the
/// index is withdrawn, no node is changed, and nothing is recorded.
#[test]
fn a_duplicate_that_is_not_a_string_fails_a_repairing_build() {
    let env = env();
    let field = env.fields_now().lookup("email").expect("email field");
    for id in [1, 2] {
        let mut record = NodeRecord::new(env.label_id("User"));
        record.set(field, Value::Int(7));
        let mut txn = env.begin();
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(id), &record)
            .expect("put");
        commit(&mut txn).expect("commit node");
    }
    let def = admit_repairing(&env);
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(&outcome, Some(IndexBuildOutcome::Failed(BuildError::Other(why)))
            if why.contains("only a string")),
        "{outcome:?}"
    );
    assert!(env.stored(&def).is_none());
    assert_eq!(email_of(&env, 1), Some(Value::Int(7)));
    assert_eq!(email_of(&env, 2), Some(Value::Int(7)));
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_repairs(def.generation)
            .expect("repairs")
            .is_empty()
    );
}

/// A repair decided from a value the node no longer holds (a writer
/// changed it after the scan) writes nothing: the writer's value stays, and
/// the backfill reads the node again.
#[test]
fn a_repair_of_a_value_changed_since_overwrites_nothing() {
    let env = env();
    env.put_user(2, "edited@x");
    let def = admit_repairing(&env);
    let builds = service(&env);

    let repaired = super::super::repair::rename_duplicate(
        &builds,
        env.as_ref(),
        &super::super::repair::RepairBuild {
            generation: def.generation,
            token: 0,
            index: &def,
            property: "email",
            issuer: None,
        },
        NodeId::from_raw(2),
        Some(&Value::String("same@x".into())),
        &super::super::repair::suffix,
    )
    .expect("repair");

    assert_eq!(repaired, super::super::repair::Repaired::Changed);
    assert_eq!(email_of(&env, 2), Some(Value::String("edited@x".into())));
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_repairs(def.generation)
            .expect("repairs")
            .is_empty()
    );
}

/// Run one repair of node 2, whose `same@x` node 1 also holds, while the
/// build of `def` is running but has covered nothing yet, drawing suffixes
/// from `suffixes` in turn (the last one repeats), as the executor holding
/// the build or, with `stale`, as one the build no longer belongs to.
fn repair_node_two(
    env: &Arc<TestEnv>,
    def: &IndexDefinition,
    suffixes: &[&str],
    stale: bool,
) -> Result<super::super::repair::Repaired, BackfillError> {
    let builds = service(env);
    let older = older_transaction(env);
    builds.submit(def.generation).expect("submit");
    let running = await_running(env, def, None);
    let token = if stale { running + 1 } else { running };
    let drawn = std::cell::Cell::new(0usize);
    let next = || {
        let i = drawn.get();
        drawn.set(i + 1);
        suffixes[i.min(suffixes.len() - 1)].to_string()
    };

    let repaired = super::super::repair::rename_duplicate(
        &builds,
        env.as_ref(),
        &super::super::repair::RepairBuild {
            generation: def.generation,
            token,
            index: def,
            property: "email",
            issuer: None,
        },
        NodeId::from_raw(2),
        Some(&Value::String("same@x".into())),
        &next,
    );
    drop(older);
    builds.wait(def.generation, None).expect("wait");
    repaired
}

/// A repair rewrites user data in the name of the principal whose statement
/// asked for the build, applied only while it holds the rights: without
/// them it renames nothing and records no repair; given them, it repairs;
/// once they are taken back during the build, the next repair is refused.
#[test]
fn a_repair_runs_as_its_builds_issuer() {
    use coordinode_core::access::PrincipalId;
    use coordinode_core::txn::proposal::{MetadataCommand, Mutation};
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    env.put_user(4, "other@x");
    env.put_user(5, "other@x");
    let def = admit_repairing(&env);
    let issuer = PrincipalId::new("builder", "idp").unwrap();
    let admin = |on: bool| {
        env.engine
            .apply_proposal_at(
                &[Mutation::Command(MetadataCommand::SetDeploymentRights {
                    principal: issuer.clone(),
                    create_namespace: None,
                    admin: Some(on),
                })],
                coordinode_core::txn::timestamp::Timestamp::ZERO.as_raw(),
            )
            .unwrap();
    };
    let builds = service(&env);
    let older = older_transaction(&env);
    builds.submit(def.generation).expect("submit");
    let token = await_running(&env, &def, None);
    let repair = |node: u64, old: &str| {
        super::super::repair::rename_duplicate(
            &builds,
            env.as_ref(),
            &super::super::repair::RepairBuild {
                generation: def.generation,
                token,
                index: &def,
                property: "email",
                issuer: Some(&issuer),
            },
            NodeId::from_raw(node),
            Some(&Value::String(old.into())),
            &super::super::repair::suffix,
        )
    };

    let refused = repair(2, "same@x");
    assert!(
        matches!(&refused, Err(BackfillError::Repair(why)) if why.contains("builder")),
        "{refused:?}"
    );
    assert_eq!(email_of(&env, 2), Some(Value::String("same@x".into())));

    admin(true);
    assert_eq!(
        repair(2, "same@x").expect("repair with the rights"),
        super::super::repair::Repaired::Done
    );
    assert_ne!(email_of(&env, 2), Some(Value::String("same@x".into())));

    admin(false);
    let refused = repair(5, "other@x");
    assert!(
        matches!(&refused, Err(BackfillError::Repair(why)) if why.contains("builder")),
        "{refused:?}"
    );
    assert_eq!(email_of(&env, 5), Some(Value::String("other@x".into())));
    assert_eq!(
        LocalIndexStore::new(&env.engine)
            .list_repairs(def.generation)
            .expect("repairs")
            .len(),
        1,
        "only the repair made with the rights is recorded"
    );
    drop(older);
}

/// A suffix whose result another node already holds is not taken: the
/// repair draws another one and gives the node that value.
#[test]
fn a_repair_redraws_a_suffix_another_node_holds() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    env.put_user(3, "same@x_aaaaaaaa");
    let def = admit_repairing(&env);

    let repaired = repair_node_two(&env, &def, &["aaaaaaaa", "bbbbbbbb"], false).expect("repair");

    assert_eq!(repaired, super::super::repair::Repaired::Done);
    assert_eq!(
        email_of(&env, 2),
        Some(Value::String("same@x_bbbbbbbb".into()))
    );
    assert_eq!(
        email_of(&env, 3),
        Some(Value::String("same@x_aaaaaaaa".into()))
    );
    let repairs = LocalIndexStore::new(&env.engine)
        .list_repairs(def.generation)
        .expect("repairs");
    assert_eq!(repairs.len(), 1);
    assert_eq!(repairs[0].new, "same@x_bbbbbbbb");
}

/// When every suffix drawn gives a value another node holds, the repair
/// gives up with an error naming the property and the value, and changes
/// nothing.
#[test]
fn a_repair_that_finds_no_free_suffix_fails_without_writing() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    env.put_user(3, "same@x_aaaaaaaa");
    let def = admit_repairing(&env);

    let refused = repair_node_two(&env, &def, &["aaaaaaaa"], false);

    assert!(
        matches!(&refused, Err(BackfillError::Repair(why))
            if why.contains("no free value of `email`") && why.contains("same@x")),
        "{refused:?}"
    );
    assert_ne!(
        email_of(&env, 2),
        Some(Value::String("same@x_aaaaaaaa".into()))
    );
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_repairs(def.generation)
            .expect("repairs")
            .iter()
            .all(|r| r.new != "same@x_aaaaaaaa")
    );
}

/// A repair prepared by an executor the build no longer belongs to (it was
/// cancelled or taken over while the repair was being prepared) commits
/// nothing: the node keeps its value and no repair is recorded for it.
#[test]
fn a_repair_by_an_executor_the_build_moved_from_writes_nothing() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    let def = admit_repairing(&env);

    let refused = repair_node_two(&env, &def, &["cccccccc"], true);

    assert!(
        matches!(refused, Err(BackfillError::Superseded)),
        "{refused:?}"
    );
    assert!(
        LocalIndexStore::new(&env.engine)
            .list_repairs(def.generation)
            .expect("repairs")
            .iter()
            .all(|r| r.new != "same@x_cccccccc"),
        "the stale repair is not recorded"
    );
    assert_ne!(
        email_of(&env, 2),
        Some(Value::String("same@x_cccccccc".into())),
        "the stale repair changed no node"
    );
}

/// A build that fails after it repaired a duplicate leaves the repair in
/// place, value and record: a repair is its own committed change, and the
/// failure of the build later is not a reason to undo it.
#[test]
fn a_build_failing_after_a_repair_keeps_the_repair() {
    let env = env();
    let field = env.fields_now().lookup("email").expect("email field");
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    for id in [3, 4] {
        let mut record = NodeRecord::new(env.label_id("User"));
        record.set(field, Value::Int(7));
        let mut txn = env.begin();
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(id), &record)
            .expect("put");
        commit(&mut txn).expect("commit node");
    }
    let def = admit_repairing(&env);
    let builds = service(&env);

    builds.submit(def.generation).expect("submit");
    let outcome = builds.wait(def.generation, None).expect("wait");

    assert!(
        matches!(&outcome, Some(IndexBuildOutcome::Failed(BuildError::Other(why)))
            if why.contains("only a string")),
        "{outcome:?}"
    );
    let Some(Value::String(renamed)) = email_of(&env, 2) else {
        panic!("node 2 keeps a string");
    };
    assert!(renamed.starts_with("same@x_"), "{renamed}");
    let repairs = LocalIndexStore::new(&env.engine)
        .list_repairs(def.generation)
        .expect("repairs");
    assert_eq!(repairs.len(), 1, "{repairs:?}");
    assert_eq!(repairs[0].new, renamed);
    assert_eq!(env.record(&def).expect("the outcome stays").repaired, 1);
}

/// A build taken over after it repaired a duplicate (the executor lost, as
/// after a leader change or a restart) is finished without renaming that
/// node again: the new executor reads the repaired value and finds no
/// duplicate left.
#[test]
fn a_build_taken_over_after_a_repair_renames_nothing_again() {
    let env = env();
    env.put_user(1, "same@x");
    env.put_user(2, "same@x");
    let def = admit_repairing(&env);
    let first = service(&env);
    let second = service(&env);
    env.hold_pages_after(0);

    first.submit(def.generation).expect("first takes it");
    env.await_held_page();
    let Some(Value::String(renamed)) = email_of(&env, 2) else {
        panic!("node 2 keeps a string");
    };
    assert_ne!(renamed, "same@x", "repaired by the first executor");
    let taken = await_running(&env, &def, None);
    second.submit(def.generation).expect("second takes it over");
    await_running(&env, &def, Some(taken));
    env.release_pages();
    first.wait(def.generation, None).expect("first wait");
    let outcome = second.wait(def.generation, None).expect("second wait");

    assert!(
        matches!(
            outcome,
            Some(IndexBuildOutcome::Published { indexed: Some(2) })
        ),
        "{outcome:?}"
    );
    assert_eq!(email_of(&env, 2), Some(Value::String(renamed.clone())));
    assert_eq!(env.holders(&def, &renamed), [2]);
    let repairs = LocalIndexStore::new(&env.engine)
        .list_repairs(def.generation)
        .expect("repairs");
    assert_eq!(repairs.len(), 1, "{repairs:?}");
    assert_eq!(env.record(&def).expect("record").repaired, 1);
}

/// A build cancelled after one of its pages put a moved carrier's entry in a
/// part of the new index leaves nothing in that part: the cancellation that
/// withdraws the index clears its parts with its own entries. Before the
/// withdrawal cleared the parts, the entry stayed under a generation no
/// definition named any more.
#[test]
fn a_cancelled_build_leaves_nothing_in_its_parts() {
    use coordinode_core::schema::definition::{LabelCandidate, LabelSchema, PlacementPolicy};
    use coordinode_modality::{LocalSchemaStore, PartRole, SchemaStore as _};

    let env = env();
    let total = 600;
    let admin = env.label_id("Admin");
    let user = env.label_id("User");
    let field = env.fields_now().lookup("email").expect("email field");
    for id in 1..=total {
        let mut record = NodeRecord::new(admin);
        record.set(field, Value::String(format!("a{id}@x")));
        let mut txn = env.begin();
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(id), &record)
            .expect("put");
        commit(&mut txn).expect("commit node");
    }
    let schemas = LocalSchemaStore::new(&env.engine);
    let mut declared = LabelSchema::new("Admin", PlacementPolicy::NodeId);
    declared.schema_revision = 1;
    schemas.save_label(&declared).expect("declare Admin");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );

    // Admin comes to imply User, as a candidate being proved: the build puts
    // the Admin nodes in the part of User's gained carriers.
    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    let operation = store.allocate_generation_txn(&mut txn).expect("operation");
    crate::index::reconcile::propose_parts_txn(
        &env.engine,
        &mut txn,
        operation,
        &[(user, "User".to_string())],
        &crate::index::overlap::ChangeScope::default(),
    )
    .expect("propose the parts");
    let mut next = declared.clone();
    next.schema_revision = 2;
    next.set_candidate(LabelCandidate {
        properties: next.properties.clone(),
        mode: next.mode,
        implies: Some(vec!["User".to_string()]),
        operation,
    });
    schemas
        .publish_candidate_txn(&mut txn, &next)
        .expect("publish the candidate");
    commit(&mut txn).expect("commit the change");
    // A transaction stays open until it drops, committed or not: kept, the
    // build would wait for it as an older transaction and never hold a page.
    drop(txn);
    let gained = env
        .stored(&def)
        .expect("the definition")
        .selection
        .iter()
        .find(|p| p.label == user && p.role == PartRole::Gained)
        .expect("the gained part")
        .part;
    let in_part = |email: &str| -> Vec<u64> {
        let mut txn = env.begin();
        let budget = coordinode_core::budget::QueryBudget::new(
            coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
        );
        store
            .scan_exact(
                &mut txn,
                &def.in_scope(gained),
                &[Value::String(email.into())],
                &budget,
            )
            .expect("scan")
            .expect("indexable")
            .into_iter()
            .map(NodeId::as_raw)
            .collect()
    };

    let builds = service(&env);
    env.hold_pages_after(1);
    builds.submit(def.generation).expect("submit");
    env.await_held_page();
    assert_eq!(
        in_part("a1@x"),
        vec![1],
        "the first page put its carrier in the part"
    );
    assert!(builds.cancel(def.generation).expect("cancel"));
    env.release_pages();
    let outcome = builds
        .wait(def.generation, Some(Duration::from_secs(20)))
        .expect("wait");

    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Cancelled)),
        "{outcome:?}"
    );
    assert!(env.stored(&def).is_none(), "the new index is withdrawn");
    assert!(
        in_part("a1@x").is_empty(),
        "the withdrawn index left its carrier in the part"
    );
}

/// A change staged on the label lookup while it is building, committed
/// after the lookup's own build published it ready, keeps the lookup ready
/// with the change's parts: the commit stands on the readiness its build
/// wrote, which changes nothing the change read. Before the commit built on
/// that publication, the lone change was refused as a conflict.
#[test]
fn a_change_staged_on_a_building_lookup_keeps_it_ready() {
    use coordinode_modality::PartState;

    let env = env();
    env.put_user(1, "a@x");
    let thing = env.label_id("Thing");
    let builds = service(&env);
    env.hold_pages_after(0);
    let lookup = builds
        .provision_label_lookup_for_change()
        .expect("provision")
        .expect("a new lookup");
    env.await_held_page();

    let store = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    let operation = store.allocate_generation_txn(&mut txn).expect("operation");
    crate::index::reconcile::propose_parts_txn(
        &env.engine,
        &mut txn,
        operation,
        &[(thing, "Thing".to_string())],
        &crate::index::overlap::ChangeScope::default(),
    )
    .expect("stage the parts on the building lookup");
    env.release_pages();
    let outcome = builds
        .wait(lookup, Some(Duration::from_secs(20)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    commit(&mut txn).expect("the change commits over the publication");

    let stored = store.label_lookup().expect("load").expect("the lookup");
    assert!(matches!(stored.state, IndexState::Ready), "{stored:?}");
    assert!(
        stored
            .selection
            .iter()
            .any(|p| p.label == thing && p.state == PartState::Proposed),
        "{stored:?}"
    );
}

/// The label lookup of a member, built and ready.
fn built_lookup(env: &TestEnv, builds: &IndexBuildService) -> IndexDefinition {
    let lookup = builds
        .provision_label_lookup_for_change()
        .expect("provision")
        .expect("a new lookup");
    let outcome = builds
        .wait(lookup, Some(Duration::from_secs(20)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    LocalIndexStore::new(&env.engine)
        .label_lookup()
        .expect("load")
        .expect("the lookup")
}

/// Wait for the build of `rebuilt`, which replaced `retired`, and return the
/// definition it published.
fn assert_rebuilt(
    env: &TestEnv,
    builds: &IndexBuildService,
    retired: &IndexDefinition,
    rebuilt: &IndexDefinition,
) -> IndexDefinition {
    assert_ne!(rebuilt.generation, retired.generation);
    let outcome = builds
        .wait(rebuilt.generation, Some(Duration::from_secs(20)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    let stored = env.stored(rebuilt).expect("defined");
    assert_eq!(stored.generation, rebuilt.generation);
    assert_eq!(stored.state, IndexState::Ready);
    stored
}

/// A rebuild asked for while another commit is writing the index's
/// definition, as the background publication of the label lookup does beside
/// a restore, goes on once that commit ends. Bug prevented: refused for it,
/// the rebuild was given up and the restore failed with a write conflict.
#[test]
fn a_rebuild_outlasts_a_commit_writing_its_definition() {
    let env = env();
    env.put_user(1, "a@x");
    let builds = service(&env);
    let def = built_lookup(&env, &builds);

    let mut writing = env.begin();
    LocalIndexStore::new(&env.engine)
        .put_definition_txn(&mut writing, &def)
        .expect("stage the definition");
    let held = crate::index::held_commits::writing_the_same(
        &env.engine,
        env.oracle.as_ref().expect("an oracle"),
        &writing,
    )
    .expect("hold the definition");
    drop(writing);
    let rebuild = std::thread::spawn({
        let (builds, def) = (builds.clone(), def.clone());
        move || builds.rebuild(def)
    });
    let pending = env.engine.pending_commits();
    while pending.waiting() == 0 && !rebuild.is_finished() {
        std::thread::yield_now();
    }
    let waited = pending.waiting();
    drop(held);
    let rebuilt = rebuild.join().expect("the rebuild thread");

    assert_eq!(
        waited, 1,
        "the rebuild ended beside the commit in flight: {rebuilt:?}"
    );
    let rebuilt = rebuilt.expect("the rebuild goes on once the commit ends");
    assert_rebuilt(&env, &builds, &def, &rebuilt);
}

/// A change of the definition landing between the rebuild's read of it and
/// its commit is built on, not lost: the rebuilt index has the parts the
/// change proposed. Bug prevented: the rebuild was given up as a conflict.
#[test]
fn a_rebuild_keeps_a_change_landing_under_it() {
    use coordinode_modality::PartState;

    let env = env();
    env.put_user(1, "a@x");
    let thing = env.label_id("Thing");
    let builds = service(&env);
    let def = built_lookup(&env, &builds);

    env.before_moves({
        let env = Arc::clone(&env);
        move || {
            let store = LocalIndexStore::new(&env.engine);
            let mut txn = env.begin();
            let operation = store.allocate_generation_txn(&mut txn).expect("operation");
            crate::index::reconcile::propose_parts_txn(
                &env.engine,
                &mut txn,
                operation,
                &[(thing, "Thing".to_string())],
                &crate::index::overlap::ChangeScope::default(),
            )
            .expect("stage the parts");
            commit(&mut txn).expect("the change lands under the rebuild");
            true
        }
    });
    let rebuilt = builds
        .rebuild(def.clone())
        .expect("the rebuild builds on the change");

    let stored = assert_rebuilt(&env, &builds, &def, &rebuilt);
    assert!(
        stored
            .selection
            .iter()
            .any(|p| p.label == thing && p.state == PartState::Proposed),
        "{stored:?}"
    );
}

/// A rebuild asked for a generation the index no longer serves from is
/// refused at once: it replaces no other rebuild's generation.
#[test]
fn a_rebuild_of_a_replaced_generation_is_refused() {
    let env = env();
    env.put_user(1, "a@x");
    let builds = service(&env);
    let def = built_lookup(&env, &builds);
    let rebuilt = builds.rebuild(def.clone()).expect("the first rebuild");
    let stored = assert_rebuilt(&env, &builds, &def, &rebuilt);

    let refused = builds.rebuild(def.clone());
    assert!(
        matches!(&refused, Err(why) if why.contains(&format!(
            "no longer serves from generation {}",
            def.generation.as_raw()
        ))),
        "{refused:?}"
    );
    assert_eq!(env.stored(&def), Some(stored), "the index is untouched");
}

/// A node stored before the label lookup existed and given another label
/// after the lookup was registered, before the build read it, has both
/// labels in the published lookup, one posting each: its writer staged only
/// the label it added, and the build stages the rest. A commit in flight
/// below that write, whose one effect is a node row outside the shard, holds
/// back neither the build's reads nor its commit. Bugs prevented: a row
/// written after the build's boundary was passed over as maintained, losing
/// its unchanged label; the boundary taken from a snapshot lowered by the
/// commit in flight passed over rows no writer maintained; and a page
/// validated from below that commit refused itself on the writer's posting.
#[test]
fn a_lookup_build_holds_every_label_of_a_node_relabelled_since_its_registration() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_modality::{Interpretation, LabelMembership, LabelScope};
    use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};

    let env = env();
    let [node_tree, _] = LocalNodeStore::row_trees(&env.engine);
    let (probe, extra) = (env.label_id("Probe"), env.label_id("Extra"));
    let node = NodeId::from_raw(1);
    let put = |labels: &[LabelId], txn: &mut Transaction<'_>| {
        let mut record = NodeRecord::new(labels[0]);
        for label in &labels[1..] {
            record.add_label(*label);
        }
        LocalNodeStore.put(txn, 1, node, &record).expect("put");
    };
    let mut txn = env.begin();
    put(&[probe], &mut txn);
    commit(&mut txn).expect("store the node");
    drop(txn);

    // The external point: one write of a node row outside every shard.
    let pending = Arc::clone(env.engine.pending_commits());
    let (held_at, held) = pending
        .admit(
            || env.oracle.as_ref().expect("an oracle").next().as_raw(),
            vec![(node_tree, b"unrelated".to_vec())],
            Vec::new(),
            (
                EffectOwner::Namespace(env.engine.namespace()),
                Footprint::SinglePoint,
            ),
            AdmissionWait::Refuse,
            None,
        )
        .expect("hold an unrelated key");
    // Open before the lookup is registered: the build waits for it.
    let older = older_transaction(&env);
    let builds = service(&env);
    let lookup = builds
        .provision_label_lookup_for_change()
        .expect("provision")
        .expect("a new lookup");
    let store = LocalIndexStore::new(&env.engine);
    let def = store.label_lookup().expect("load").expect("the lookup");

    // A writer of the registered lookup adds Extra: it stages only what it
    // changes, above the commit in flight.
    let mut txn = env.begin();
    put(&[probe, extra], &mut txn);
    store
        .stage_label_postings_txn(
            &mut txn,
            &def,
            1,
            node,
            LabelMembership::settled(&[probe]),
            LabelMembership::settled(&[probe, extra]),
        )
        .expect("stage the added label");
    commit(&mut txn).expect("relabel the node");
    drop(txn);
    drop(older);

    let outcome = builds
        .wait(lookup, Some(Duration::from_secs(20)))
        .expect("wait");
    assert!(
        matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
        "{outcome:?}"
    );
    assert_eq!(
        pending.in_flight_at(
            held_at,
            coordinode_storage::engine::pending::ViewScope::Deployment
        ),
        Some(held_at),
        "the commit in flight landed before the build published"
    );
    drop(held);

    let def = store.label_lookup().expect("load").expect("the lookup");
    assert!(matches!(def.state, IndexState::Ready), "{def:?}");
    let txn = env.begin();
    let budget = coordinode_core::budget::QueryBudget::new(
        coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
    );
    for label in [probe, extra] {
        let mut members = Vec::new();
        store
            .label_members::<StoreError>(
                &txn,
                LabelScope {
                    lookup: &def,
                    shard: 1,
                    label,
                    interpretation: Interpretation::InForce,
                },
                None,
                &budget,
                |id| {
                    members.push(id.as_raw());
                    Ok(core::ops::ControlFlow::Continue(()))
                },
            )
            .expect("read the postings");
        assert_eq!(members, vec![1], "the postings of {label:?}");
    }
}

fn test_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    u64::try_from(start.elapsed().as_nanos()).expect("a short test")
}

/// What `wait` answers a statement cancelled while it waits, then one whose
/// deadline passes while it does.
pub(super) fn stopped_while_waiting<T>(
    wait: impl Fn(&QueryBudget) -> Result<T, StoreError>,
) -> [Result<T, StoreError>; 2] {
    const SOON: Duration = Duration::from_millis(100);
    let flag = coordinode_core::budget::CancelFlag::new();
    let cancelled = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(SOON);
            flag.cancel();
        });
        wait(&QueryBudget::new(u64::MAX).with_cancel(flag.clone()))
    });
    let deadline = test_clock() + SOON.as_nanos() as u64;
    let late = wait(&QueryBudget::new(u64::MAX).with_deadline(deadline, test_clock));
    [cancelled, late]
}

pub(super) fn assert_stopped<T: core::fmt::Debug>(answers: &[Result<T, StoreError>; 2]) {
    use coordinode_core::budget::BudgetStop;
    assert!(
        matches!(
            answers,
            [
                Err(StoreError::Budget(BudgetStop::Cancelled)),
                Err(StoreError::Budget(BudgetStop::Deadline)),
            ]
        ),
        "{answers:?}"
    );
}

/// A statement inspecting a build with a wait stops when it is cancelled or
/// out of time, whether an executor of its own process has the build or it
/// follows the record of another's; the build goes on and publishes its
/// index. Bug prevented: the wait saw only its own bound.
#[test]
fn a_stopped_inspection_leaves_its_build_running() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let (executing, following) = (service(&env), service(&env));
    let older = older_transaction(&env);
    executing.submit(def.generation).expect("submit");
    await_running(&env, &def, None);

    for builds in [&executing, &following] {
        assert_stopped(&stopped_while_waiting(|budget| {
            let wait = Duration::from_secs(3);
            let status = builds.status_within(def.generation, wait, &mut budget.empty_charge());
            status.map(|status| status.is_some())
        }));
    }
    assert!(
        matches!(
            env.record(&def).expect("record").state,
            BuildState::Running { .. }
        ),
        "nobody cancelled the build"
    );

    drop(older);
    assert!(matches!(
        executing.wait(def.generation, None).expect("wait"),
        Some(IndexBuildOutcome::Published { .. })
    ));
    assert_eq!(env.holders(&def, "a@x"), [1]);
}

/// A statement waiting for its build with no bound of its own still ends when
/// it is stopped; an outcome the build already has is told even to a stopped
/// statement, from the executor and from the record alike.
#[test]
fn a_stopped_statement_is_told_an_outcome_already_reached() {
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let (executing, following) = (service(&env), service(&env));
    let older = older_transaction(&env);
    executing.submit(def.generation).expect("submit");
    await_running(&env, &def, None);
    for builds in [&executing, &following] {
        assert_stopped(&stopped_while_waiting(|budget| {
            builds.wait_within(def.generation, None, budget)
        }));
    }
    let running = QueryBudget::new(u64::MAX);
    let bounded = executing
        .wait_within(def.generation, Some(Duration::from_millis(50)), &running)
        .expect("its own bound is no stop");
    assert!(bounded.is_none(), "still running: {bounded:?}");

    drop(older);
    executing.wait(def.generation, None).expect("wait");
    let stopped = QueryBudget::new(u64::MAX);
    stopped.cancel();
    for builds in [&executing, &following] {
        assert!(matches!(
            builds
                .wait_within(def.generation, None, &stopped)
                .expect("an outcome is known"),
            Some(IndexBuildOutcome::Published { .. })
        ));
    }
}

/// A statement waiting for an executor of its process sleeps until the build
/// ends or the statement is stopped, and is told at once. Bug prevented: it
/// looked again every 20 ms while nothing changed.
#[test]
fn a_statement_waiting_for_its_build_is_woken_by_events_alone() {
    const LONG: Duration = Duration::from_secs(30);
    let env = env();
    env.put_user(1, "a@x");
    let def = env.admit(
        IndexDescriptor::btree("user_email", "User", "email"),
        BuildFailure::Withdraw,
    );
    let builds = service(&env);
    let mut older = Some(older_transaction(&env));
    builds.submit(def.generation).expect("submit");
    await_running(&env, &def, None);

    for cancelled in [true, false] {
        let budget = QueryBudget::new(u64::MAX);
        let (told, parks) = std::thread::scope(|scope| {
            let wait = scope.spawn(|| {
                let told = builds.wait_within(def.generation, None, &budget);
                (told, coordinode_core::wait::parks())
            });
            let deadline = Instant::now() + LONG;
            while builds.waiting() == 0 {
                assert!(Instant::now() < deadline, "the statement never waited");
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(300));
            if cancelled {
                budget.cancel();
            } else {
                drop(older.take());
            }
            wait.join().expect("the statement")
        });
        if cancelled {
            assert!(
                matches!(
                    told,
                    Err(StoreError::Budget(
                        coordinode_core::budget::BudgetStop::Cancelled
                    ))
                ),
                "{told:?}"
            );
        } else {
            assert!(
                matches!(told, Ok(Some(IndexBuildOutcome::Published { .. }))),
                "{told:?}"
            );
        }
        assert!(parks <= 2, "cancelled={cancelled}: parked {parks} times");
        assert_eq!(builds.waiting(), 0, "its place is given up");
    }
}
