use super::*;
use crate::index::overlap::ChangeScope;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{IndexDescriptor, LocalSchemaStore, PartState};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::pending::{AdmissionWait, EffectOwner, Footprint};
use coordinode_storage::engine::transaction::CommitContext;

fn config(dir: &std::path::Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn test_engine(dir: &std::path::Path) -> StorageEngine {
    StorageEngine::open(&config(dir)).expect("open engine")
}

fn direct(engine: &StorageEngine) -> Transaction<'_> {
    Transaction::new(engine, None, Timestamp::ZERO, None)
}

/// A page's budget holds what the pass carries into it before the page
/// takes anything: carried state that alone does not fit refuses the page
/// at once, and state that fits leaves the rest of the bytes for the page.
#[test]
fn a_page_holds_what_the_pass_carries_first() {
    assert!(matches!(
        page_budget(1024, 2048),
        Err(coordinode_core::budget::BudgetStop::Memory {
            requested: 2048,
            used: 0,
            limit: 1024
        })
    ));
    let budget = page_budget(1024, 1000).expect("fits");
    assert_eq!(budget.memory_used(), 1000);
    assert!(
        budget.reserve(25).is_err(),
        "the page took past what was left"
    );
    assert!(budget.reserve(24).is_ok());
}

/// A change put in force keeps its parts until its fold brings them back to
/// the index's own entries. A change of the same label published meanwhile
/// is refused, as it would be while the first is certified: two changes'
/// parts never stand side by side, so a reader or writer selects at most one
/// gained and one retired part. Before the check covered the concluded
/// change too, the second change was admitted beside the unfolded parts.
#[test]
fn a_change_waits_for_the_previous_one_to_be_folded() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let indexes = LocalIndexStore::new(&engine);
    let mut lookup = indexes
        .publish_label_lookup_txn(&mut direct(&engine), IndexDescriptor::label_lookup())
        .expect("publish the lookup")
        .expect("a lookup");
    let thing = LocalSchemaStore::new(&engine)
        .bind_label("Thing")
        .expect("bind label");
    let first = GenerationId::from_raw(1_000);
    lookup.propose_parts(
        thing,
        first,
        GenerationId::from_raw(1_001),
        GenerationId::from_raw(1_002),
    );
    lookup.conclude_parts(first, PartState::InForce);
    indexes
        .put_definition_txn(&mut direct(&engine), &lookup)
        .expect("record the concluded parts");

    let refused = propose_parts_txn(
        &engine,
        &mut direct(&engine),
        GenerationId::from_raw(2_000),
        &[(thing, "Thing".to_string())],
        &ChangeScope::default(),
    );

    match refused {
        Err(StoreError::PartsNotFolded { label, name }) => {
            assert_eq!((label, name.as_str()), (thing, "Thing"));
        }
        other => panic!("the second change was admitted beside unfolded parts: {other:?}"),
    }
}

/// A label lookup that keeps the two parts of one change put in force, and
/// what a fold of them needs, with one commit in flight below the write of
/// those parts.
struct Unfolded {
    engine: std::sync::Arc<StorageEngine>,
    oracle: std::sync::Arc<TimestampOracle>,
    lookup: IndexDefinition,
    _dir: tempfile::TempDir,
}

/// What ended one attempt of a fold's step to commit.
#[derive(Debug, PartialEq)]
struct Refused {
    /// The step's view, which holds the writes below it.
    view: Option<u64>,
    why: String,
}

impl Unfolded {
    /// The lookup is published, then a commit with `effects` is admitted,
    /// then the parts are recorded in force.
    fn above(effects: impl FnOnce(&StorageEngine) -> (EffectOwner, Footprint)) -> (Self, Holder) {
        let dir = tempfile::tempdir().expect("tempdir");
        // One clock for the engine and its transactions: the commit held and
        // the write of the parts are ordered by it.
        let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1)));
        let engine = StorageEngine::open_with_oracle(&config(dir.path()), oracle.clone());
        let engine = std::sync::Arc::new(engine.expect("open engine"));
        let indexes = LocalIndexStore::new(&engine);
        let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
        let mut lookup = indexes
            .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
            .expect("publish the lookup")
            .expect("a lookup");
        commit(&mut txn).expect("commit the lookup");
        drop(txn);
        let thing = LocalSchemaStore::new(&engine)
            .bind_label("Thing")
            .expect("bind label");
        let holder = Holder::start(&engine, &oracle, effects(&engine));
        let change = GenerationId::from_raw(1_000);
        lookup.propose_parts(
            thing,
            change,
            GenerationId::from_raw(1_001),
            GenerationId::from_raw(1_002),
        );
        lookup.conclude_parts(change, PartState::InForce);
        let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
        indexes
            .put_definition_txn(&mut txn, &lookup)
            .expect("record the parts");
        commit(&mut txn).expect("commit the parts");
        drop(txn);
        let unfolded = Self {
            engine,
            oracle,
            lookup,
            _dir: dir,
        };
        assert_eq!(unfolded.engine.pending_commits().in_flight(), 1);
        let (held_at, written_at) = (holder.at, unfolded.written_at());
        assert!(
            held_at < written_at,
            "held at {held_at}, written at {written_at}"
        );
        (unfolded, holder)
    }

    /// The commit that wrote the definition as it stands.
    fn written_at(&self) -> u64 {
        LocalIndexStore::new(&self.engine)
            .definition_version(self.lookup.id)
            .expect("read")
            .expect("the lookup")
    }

    /// The parts the stored definition keeps.
    fn parts(&self) -> Vec<SelectionPart> {
        LocalIndexStore::new(&self.engine)
            .load_definition(self.lookup.id)
            .expect("read")
            .expect("the lookup")
            .selection
    }

    /// Write the definition again as it stands, above every commit admitted
    /// so far.
    fn rewrite(&self) {
        let indexes = LocalIndexStore::new(&self.engine);
        let mut txn = Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next());
        let (lookup, version) = indexes
            .definition_versioned(self.lookup.id)
            .expect("read")
            .expect("the lookup");
        indexes
            .build_on_definition_txn(&mut txn, lookup.id, version)
            .expect("build on it");
        indexes
            .put_definition_txn(&mut txn, &lookup)
            .expect("write it again");
        commit(&mut txn).expect("commit the definition");
    }

    /// Fold every part, telling `refused` of each commit that did not land.
    fn fold(
        &self,
        stop: Option<&core::sync::atomic::AtomicBool>,
        refused: &parking_lot::Mutex<Vec<Refused>>,
    ) -> Result<u64, BackfillError> {
        self.fold_meeting(stop, refused, &|| ())
    }

    /// [`Self::fold`] with `meanwhile` run before each commit of a step.
    fn fold_meeting(
        &self,
        stop: Option<&core::sync::atomic::AtomicBool>,
        refused: &parking_lot::Mutex<Vec<Refused>>,
        meanwhile: &dyn Fn(),
    ) -> Result<u64, BackfillError> {
        Fold {
            stop,
            ..self.whole_fold()
        }
        .run(&mut |txn| {
            let view = txn.snapshot();
            meanwhile();
            commit(txn).inspect_err(|error| {
                refused.lock().push(Refused {
                    view,
                    why: match error {
                        CommitError::Conflict(_) => "conflict".into(),
                        other => format!("{other:?}"),
                    },
                });
            })
        })
    }

    /// A fold nothing stops, telling nobody of what it changes.
    fn whole_fold(&self) -> Fold<'_> {
        Fold {
            engine: &self.engine,
            oracle: Some(&self.oracle),
            stop: None,
            registry: None,
            dropped: None,
            turns: None,
            page: 16,
            page_bytes: 1 << 20,
        }
    }

    /// Record a ready B-tree index on `:Thing(title)`, with the parts of a
    /// change put in force when `concluded`.
    fn with_title_index(&self, concluded: bool) -> IndexDefinition {
        let mut index = IndexDescriptor::btree("thing_title", "Thing", "title").bind(
            coordinode_modality::index_def::IndexId::from_raw(900),
            GenerationId::from_raw(900),
        );
        index.state = coordinode_modality::IndexState::Ready;
        if concluded {
            let change = GenerationId::from_raw(3_000);
            index.propose_parts(
                self.label("Thing"),
                change,
                GenerationId::from_raw(3_001),
                GenerationId::from_raw(3_002),
            );
            index.conclude_parts(change, PartState::InForce);
        }
        self.put(&index);
        index
    }

    fn label(&self, name: &str) -> LabelId {
        LocalSchemaStore::new(&self.engine)
            .bind_label(name)
            .expect("bind label")
    }

    fn put(&self, def: &IndexDefinition) {
        let mut txn = self.begin();
        LocalIndexStore::new(&self.engine)
            .put_definition_txn(&mut txn, def)
            .expect("stage the definition");
        commit(&mut txn).expect("commit the definition");
    }

    fn begin(&self) -> Transaction<'_> {
        Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next())
    }

    fn stored(&self, id: coordinode_modality::index_def::IndexId) -> Option<IndexDefinition> {
        LocalIndexStore::new(&self.engine)
            .load_definition(id)
            .expect("read")
    }

    /// Stage in `txn` what a write of a new `:Thing` does to its indexes.
    fn write_thing(&self, registry: &crate::index::IndexRegistry, txn: &mut Transaction<'_>) {
        use coordinode_core::graph::types::Value;
        let thing = [self.label("Thing")];
        let node = coordinode_core::graph::node::NodeId::from_raw(self.oracle.next().as_raw());
        let lookup = registry.label_lookup_to_write(&self.engine).expect("read");
        let (lookup, version) = lookup.expect("the lookup is registered");
        let held = coordinode_modality::LabelMembership {
            in_force: &thing,
            candidate: &thing,
        };
        registry
            .on_labels_held(&self.engine, txn, (&lookup, version), 1, node, held)
            .expect("stage the posting");
        registry
            .on_node_created(
                &self.engine,
                txn,
                1,
                &crate::index::registry::NodeState {
                    node_id: node,
                    valid_from: None,
                    label: "Thing",
                    value_of: &|_| Some(Value::String("a".into())),
                    carried: crate::index::registry::Carried::SETTLED,
                },
                &|_| None,
                &mut Vec::new(),
            )
            .expect("stage the entry");
    }

    /// Whether a thread waits for a commit in flight, asked until one does or
    /// `ended` says none will.
    fn waits(&self, ended: impl Fn() -> bool) -> bool {
        crate::index::held_commits::waited_for(&self.engine, ended)
    }
}

fn commit(txn: &mut Transaction<'_>) -> Result<(), CommitError> {
    let wc = WriteConcern::majority();
    txn.commit(&CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    })
    .map(drop)
}

/// A commit in flight, held by a thread of its own until told to end.
struct Holder {
    /// Its timestamp.
    at: u64,
    end: std::sync::mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl Holder {
    /// Of one key of the node rows, with `effects`.
    fn start(
        engine: &std::sync::Arc<StorageEngine>,
        oracle: &std::sync::Arc<TimestampOracle>,
        effects: (EffectOwner, Footprint),
    ) -> Self {
        let (engine, oracle) = (std::sync::Arc::clone(engine), std::sync::Arc::clone(oracle));
        let (end, ended) = std::sync::mpsc::channel();
        let (admitted, admission) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let [node_tree, _] = LocalNodeStore::row_trees(&engine);
            // A key of its own: several may be in flight at once.
            let key = oracle.next().as_raw().to_be_bytes().to_vec();
            let (at, held) = engine
                .pending_commits()
                .admit(
                    || oracle.next().as_raw(),
                    vec![(node_tree, key)],
                    Vec::new(),
                    effects,
                    AdmissionWait::Refuse,
                    None,
                )
                .expect("hold a commit in flight");
            admitted.send(at).expect("the test waits for it");
            // A test that failed ends it too.
            ended.recv().unwrap_or_default();
            drop(held);
        });
        let at = admission.recv().expect("the commit is admitted");
        Self { at, end, thread }
    }

    fn end(self) {
        self.end.send(()).expect("the holder waits");
        self.thread.join().expect("the holder ends");
    }
}

/// A commit of unknown effects, which any view stays below.
fn unknown(_: &StorageEngine) -> (EffectOwner, Footprint) {
    (EffectOwner::Shared, Footprint::Unknown)
}

/// A `:Task` node, and a change published for certification: `Task` comes to
/// imply `Thing`.
struct Proposed {
    engine: StorageEngine,
    oracle: std::sync::Arc<TimestampOracle>,
    interner: FieldInterner,
    operation: GenerationId,
    _dir: tempfile::TempDir,
}

impl Proposed {
    fn new() -> Self {
        use coordinode_core::schema::definition::{LabelCandidate, LabelSchema};
        use coordinode_modality::SchemaStore as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1)));
        let engine = StorageEngine::open_with_oracle(&config(dir.path()), oracle.clone())
            .expect("open engine");
        let begin = || Transaction::begin(&engine, Some(&oracle), oracle.next());
        let schemas = LocalSchemaStore::new(&engine);
        let [thing, task] = ["Thing", "Task"].map(|l| schemas.bind_label(l).expect("bind label"));
        let operation = GenerationId::from_raw(1_000);
        let mut txn = begin();
        LocalIndexStore::new(&engine)
            .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
            .expect("publish the lookup")
            .expect("a lookup");
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(1), &NodeRecord::new(task))
            .expect("put");
        commit(&mut txn).expect("commit the lookup and the task");
        let mut schema = LabelSchema::new_node_id("Task");
        schema.set_candidate(LabelCandidate {
            properties: schema.properties.clone(),
            mode: schema.mode,
            implies: Some(vec!["Thing".into()]),
            operation,
        });
        let mut txn = begin();
        schemas
            .publish_candidate_txn(&mut txn, &schema)
            .expect("publish the candidate");
        propose_parts_txn(
            &engine,
            &mut txn,
            operation,
            &[(thing, "Thing".into())],
            &ChangeScope::default(),
        )
        .expect("propose the parts");
        commit(&mut txn).expect("commit the candidate");
        drop(txn);
        Self {
            engine,
            oracle,
            interner: FieldInterner::new(),
            operation,
            _dir: dir,
        }
    }

    /// The placement of the change, waiting at most `lag_wait`.
    fn placement(&self, lag_wait: std::time::Duration) -> Reconcile<'_> {
        Reconcile {
            engine: &self.engine,
            oracle: Some(&self.oracle),
            interner: &self.interner,
            shard_id: 1,
            operation: self.operation,
            page: 16,
            page_bytes: 1 << 20,
            lag_wait,
            stop: None,
        }
    }
}

/// A page of a change's placement refused because another commit in flight
/// writes the postings it writes waits for that commit and is read again
/// above it.
/// Bug prevented: the page was read again at once, below the same commit,
/// until its refusals ran out and the change was refused.
#[test]
fn a_placement_waits_for_the_commit_in_flight_that_refuses_it() {
    use crate::index::held_commits::{waited_for, writing_the_same};
    let proposed = Proposed::new();
    let (engine, oracle) = (&proposed.engine, &proposed.oracle);
    let held = parking_lot::Mutex::new(None);
    let mut attempts = 0;

    let (waited, placed) = std::thread::scope(|scope| {
        let place = scope.spawn(|| {
            let placement = proposed.placement(std::time::Duration::from_secs(60));
            placement.run(&mut |txn| {
                attempts += 1;
                if attempts == 1 {
                    let writer = writing_the_same(engine, oracle, txn);
                    *held.lock() = Some(writer.expect("hold a commit in flight"));
                }
                commit(txn)
            })
        });
        let waited = waited_for(engine, || place.is_finished());
        drop(held.lock().take());
        (waited, place.join().expect("the placement ends"))
    });

    assert!(
        waited,
        "the placement ended below the commit after {attempts} attempts: {placed:?}"
    );
    assert_eq!(placed.expect("placed"), 1);
    assert_eq!(attempts, 3);
}

/// A page of a change's placement refused because the leadership changed is
/// read again at once, whatever commit keeps its view low.
/// Bug prevented: a new leader's certification stood still for a write that
/// had nothing to do with the refusal.
#[test]
fn a_placement_refused_by_a_new_leader_waits_for_no_commit() {
    let proposed = Proposed::new();
    let mut held = None;
    let mut attempts = 0;

    // The commit stays in flight: a placement waiting for it fails.
    let placement = proposed.placement(std::time::Duration::from_millis(20));
    let placed = placement.run(&mut |txn| {
        attempts += 1;
        match attempts {
            1 => {
                let other = crate::index::held_commits::writing_elsewhere(
                    &proposed.engine,
                    &proposed.oracle,
                );
                held = Some(other.expect("hold a commit in flight"));
                Err(CommitError::LeadershipChanged { term: 2 })
            }
            // The page now reads below the commit in flight.
            2 => Err(CommitError::LeadershipChanged { term: 3 }),
            _ => commit(txn),
        }
    });

    assert_eq!(placed.expect("placed beside the commit in flight"), 1);
    assert_eq!(attempts, 3);
    drop(held);
}

/// A step of a fold the log took nothing of, though no write conflicts with
/// it, is counted and tried again, not held for an unrelated commit in
/// flight, which a fold would wait for however long it takes.
#[test]
fn a_fold_refused_by_the_log_waits_for_no_commit() {
    use crate::index::held_commits::{REFUSED_BY_THE_LOG, commit_refused_with, writing_elsewhere};
    for refusal in &REFUSED_BY_THE_LOG {
        let (unfolded, holder) = Unfolded::above(unknown);
        holder.end();
        // Every step reads below this commit, above the definition's write.
        let held = writing_elsewhere(&unfolded.engine, &unfolded.oracle);
        let held = held.expect("hold a commit in flight");

        let (waited, folded) = std::thread::scope(|scope| {
            let fold = scope.spawn(|| {
                let fold = unfolded.whole_fold();
                fold.run(&mut |txn| commit_refused_with(txn, refusal))
            });
            let waited = unfolded.waits(|| fold.is_finished());
            drop(held);
            (waited, fold.join().expect("the fold ends"))
        });

        assert!(!waited, "{refusal:?}: the fold waited for the commit");
        assert!(
            matches!(folded, Err(BackfillError::Contended)),
            "{refusal:?}: {folded:?}"
        );
        assert_eq!(unfolded.parts().len(), 2, "{refusal:?}");
    }
}

/// A fold whose view a commit in flight holds below the write of the
/// definition is refused by that write, waits for the commit and ends its
/// work once it has ended, without another call.
/// Bug prevented: the step was read again at once, below the same commit,
/// until the refusals ran out and the parts stayed.
#[test]
fn a_fold_waits_for_the_commit_its_view_stays_below() {
    let (unfolded, holder) = Unfolded::above(unknown);
    let (held_at, written_at) = (holder.at, unfolded.written_at());
    let refused = parking_lot::Mutex::new(Vec::new());

    let (waited, folded) = std::thread::scope(|scope| {
        let fold = scope.spawn(|| unfolded.fold(None, &refused));
        let waited = unfolded.waits(|| fold.is_finished());
        holder.end();
        (waited, fold.join().expect("the fold ends"))
    });

    let refused = refused.into_inner();
    let first = refused.first().expect("the first step is refused");
    assert_eq!(first.view, Some(held_at), "held by the commit in flight");
    assert!(held_at < written_at, "{held_at} below {written_at}");
    assert_eq!(first.why, "conflict");
    assert!(
        waited,
        "the fold ended below the commit after {} refusals: {folded:?}, parts {:?}",
        refused.len(),
        unfolded.parts()
    );
    assert_eq!(folded.expect("folded"), 2);
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(unfolded.parts(), []);
}

/// A fold refused more often than a step may meet conflicts, each time by a
/// definition its view stays below for a commit in flight, waits each of them
/// out and ends its work: what it waited for is no conflict it lost.
/// Bug prevented: the refusals were counted before the wait, so the fold gave
/// up on the sixty-fifth and the parts stayed.
#[test]
fn a_fold_outlasts_any_number_of_commits_its_view_stays_below() {
    const ROUNDS: usize = 66;

    let (unfolded, mut holder) = Unfolded::above(unknown);
    let refused = parking_lot::Mutex::new(Vec::new());

    let folded = std::thread::scope(|scope| {
        let fold = scope.spawn(|| unfolded.fold(None, &refused));
        for _ in 1..ROUNDS {
            if !unfolded.waits(|| fold.is_finished()) {
                break;
            }
            // The next one is in flight below the definition written again
            // before the one waited for ends.
            let next = Holder::start(
                &unfolded.engine,
                &unfolded.oracle,
                unknown(&unfolded.engine),
            );
            unfolded.rewrite();
            std::mem::replace(&mut holder, next).end();
        }
        unfolded.waits(|| fold.is_finished());
        holder.end();
        fold.join().expect("the fold ends")
    });

    let refused = refused.into_inner();
    assert!(
        folded.is_ok(),
        "gave up after {} refusals: {folded:?}, parts {:?}",
        refused.len(),
        unfolded.parts()
    );
    assert_eq!(refused.len(), ROUNDS);
    assert_eq!(unfolded.parts(), []);
}

/// A fold whose definition another writer keeps changing, with no commit in
/// flight to wait for, gives up after a bounded number of refusals.
#[test]
fn a_fold_losing_to_a_writer_gives_up() {
    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    let refused = parking_lot::Mutex::new(Vec::new());

    let folded = unfolded.fold_meeting(None, &refused, &|| unfolded.rewrite());

    assert!(
        matches!(folded, Err(BackfillError::Contended)),
        "{folded:?}"
    );
    assert_eq!(refused.into_inner().len(), 65);
    assert_eq!(unfolded.parts().len(), 2);
}

/// A fold waiting for a commit in flight ends when the process closes, the
/// commit still in flight, and leaves the parts as they are.
#[test]
fn a_waiting_fold_ends_when_the_process_closes() {
    use core::sync::atomic::{AtomicBool, Ordering};

    let (unfolded, holder) = Unfolded::above(unknown);
    let parts = unfolded.parts();
    let refused = parking_lot::Mutex::new(Vec::new());
    let stop = AtomicBool::new(false);

    let (waited, folded) = std::thread::scope(|scope| {
        let fold = scope.spawn(|| unfolded.fold(Some(&stop), &refused));
        // It parks before the stop is set: the top of the loop never sees it.
        let waited = unfolded.waits(|| fold.is_finished());
        stop.store(true, Ordering::Release);
        unfolded.engine.pending_commits().wake_waiters();
        (waited, fold.join().expect("the fold ends"))
    });

    assert!(waited, "the fold never waited: {folded:?}");
    assert!(matches!(folded, Err(BackfillError::Stopped)), "{folded:?}");
    assert_eq!(refused.into_inner().len(), 1);
    assert_eq!(unfolded.engine.pending_commits().in_flight(), 1);
    assert_eq!(unfolded.parts(), parts);
    holder.end();
}

/// A commit in flight that changes nothing a fold reads holds back neither
/// its view nor its commit: one node row of the namespace, or anything of
/// another namespace.
#[test]
fn a_fold_passes_commits_that_change_nothing_it_reads() {
    fn own_row(engine: &StorageEngine) -> (EffectOwner, Footprint) {
        (
            EffectOwner::Namespace(engine.namespace()),
            Footprint::SinglePoint,
        )
    }
    fn elsewhere(engine: &StorageEngine) -> (EffectOwner, Footprint) {
        let other = engine.namespace().as_raw().checked_add(1);
        let other = NamespaceId::from_raw(other.expect("another namespace"));
        (EffectOwner::Namespace(other), Footprint::Unknown)
    }
    for (unfolded, holder) in [Unfolded::above(own_row), Unfolded::above(elsewhere)] {
        let refused = parking_lot::Mutex::new(Vec::new());
        let folded = unfolded.fold(None, &refused).expect("folded");
        assert_eq!(folded, 2);
        assert_eq!(refused.into_inner(), []);
        assert_eq!(unfolded.parts(), []);
        assert_eq!(unfolded.engine.pending_commits().in_flight(), 1);
        holder.end();
    }
}

/// A write begun once a fold's commit shows binds to the definitions that
/// commit wrote, before the fold has registered them, and commits. Bug
/// prevented: it was bound to the registered definition the commit had
/// replaced and refused for a change made before it began.
#[test]
fn a_write_begun_after_a_folds_commit_is_not_refused_for_it() {
    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    unfolded.with_title_index(true);
    let registry = crate::index::IndexRegistry::new();
    registry.load_all(&unfolded.engine).expect("register");
    let mut written = 0;

    let folded = Fold {
        registry: Some(&registry),
        ..unfolded.whole_fold()
    }
    .run(&mut |step| {
        commit(step)?;
        let mut writer = unfolded.begin();
        unfolded.write_thing(&registry, &mut writer);
        commit(&mut writer).expect("the write began after the fold's commit");
        written += 1;
        Ok(())
    })
    .expect("folded");

    // A step for each of the two indexes, dropping both its parts.
    assert_eq!((folded, written), (4, 2));
    let (lookup, version) = registry.label_lookup_published().expect("the lookup");
    assert_eq!(
        (lookup.selection, version),
        (vec![], Some(unfolded.written_at()))
    );
}

/// A write bound to an index before a fold's commit changes its definition
/// is refused, so it never lands under parts that are gone.
#[test]
fn a_write_bound_before_a_folds_commit_is_refused() {
    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    unfolded.with_title_index(true);
    let registry = crate::index::IndexRegistry::new();
    registry.load_all(&unfolded.engine).expect("register");
    let mut refused = 0;

    Fold {
        registry: Some(&registry),
        ..unfolded.whole_fold()
    }
    .run(&mut |step| {
        let mut writer = unfolded.begin();
        unfolded.write_thing(&registry, &mut writer);
        commit(step)?;
        let outcome = commit(&mut writer);
        assert!(
            matches!(outcome, Err(CommitError::Conflict(_))),
            "{outcome:?}"
        );
        refused += 1;
        Ok(())
    })
    .expect("folded");

    // At the one rewrite of each of the two indexes.
    assert_eq!(refused, 2);
}

/// One commit of a fold drops as many parts as its page has places for, an
/// entry it moves taking one place as well, and nothing is lost between the
/// pages: every entry ends in the index's own scope.
/// Bug prevented: each part took a commit of its own however little it held,
/// and every one of hundreds refused the writes it overlapped.
// Which scope an entry stands in is what a store hides from its readers.
#[allow(clippy::disallowed_types)]
#[test]
fn a_fold_drops_the_parts_a_page_has_room_for_together() {
    use coordinode_core::index::encoding::generation_ranges;
    use coordinode_storage::engine::partition::Partition;

    const LABELS: u64 = 5;
    // Entries in the gained part of the first label: shape tag, generation,
    // then the rest of a key, which a fold does not look into.
    const ENTRIES: u8 = 3;

    // (places in a page, commits the fold takes): a part whose last entry took
    // the last place goes with it.
    for (page, commits) in [(13, 1), (12, 2), (3, 4), (1, 12)] {
        let (unfolded, holder) = Unfolded::above(unknown);
        holder.end();
        // The lookup has a part of each kind already.
        let mut lookup = unfolded.stored(unfolded.lookup.id).expect("the lookup");
        let change = GenerationId::from_raw(1_000);
        for at in 1..LABELS {
            lookup.propose_parts(
                unfolded.label(&format!("Thing{at}")),
                change,
                GenerationId::from_raw(1_001 + 2 * at),
                GenerationId::from_raw(1_002 + 2 * at),
            );
        }
        lookup.conclude_parts(change, PartState::InForce);
        unfolded.put(&lookup);
        let (gained, _) = generation_ranges(GenerationId::from_raw(1_001))[0].clone();
        let (own, own_end) = generation_ranges(lookup.generation)[0].clone();
        let mut txn = unfolded.begin();
        for at in 0..ENTRIES {
            let key = [gained.as_slice(), &[at]].concat();
            txn.put(Partition::Idx, &key, &[at]).expect("an entry");
        }
        commit(&mut txn).expect("commit the entries");
        drop(txn);

        let mut steps = 0;
        let folded = Fold {
            page,
            ..unfolded.whole_fold()
        }
        .run(&mut |step| {
            steps += 1;
            commit(step)
        })
        .expect("folded");

        assert_eq!((folded, steps), (2 * LABELS, commits), "pages of {page}");
        assert_eq!(unfolded.parts(), [], "pages of {page}");
        let moved: Vec<u8> = unfolded
            .engine
            .range_scan(Partition::Idx, &own, &own_end)
            .expect("scan")
            .map(|entry| entry.into_inner().expect("read").1[0])
            .collect();
        assert_eq!(moved, [0, 1, 2], "pages of {page}");
    }
}

/// A change is published over indexes whose earlier parts a fold took back
/// after the publication listed them, and after its transaction began. Bug
/// prevented: it was refused as changed meanwhile, an internal error to the
/// caller, or lost its commit to the fold.
#[test]
fn a_change_is_proposed_on_indexes_folded_since_they_were_listed() {
    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    let title = unfolded.with_title_index(true);
    let thing = unfolded.label("Thing");
    let change = GenerationId::from_raw(2_000);
    let unfolded = std::rc::Rc::new(unfolded);
    let folding = std::rc::Rc::clone(&unfolded);
    AFTER_PARTS_LISTED.set(Some(Box::new(move || {
        let refused = parking_lot::Mutex::new(Vec::new());
        assert_eq!(folding.fold(None, &refused).expect("folded"), 4);
    })));

    let mut txn = unfolded.begin();
    propose_parts_txn(
        &unfolded.engine,
        &mut txn,
        change,
        &[(thing, "Thing".to_string())],
        &ChangeScope::default(),
    )
    .expect("propose");
    commit(&mut txn).expect("nothing changed since the indexes were read");

    for id in [unfolded.lookup.id, title.id] {
        let def = unfolded.stored(id).expect("the index");
        assert_eq!(def.selection.len(), 2, "{def:?}");
        assert!(
            def.selection
                .iter()
                .all(|p| p.operation == change && p.state == PartState::Proposed),
            "{def:?}"
        );
    }
}

/// The list of the concluded changes a publication has judged is paid for
/// before it grows: a budget that only the listed indexes fit is refused
/// there. Bug prevented: the list grew out of the budget's sight.
#[test]
fn the_changes_a_publication_judges_are_paid_for() {
    use coordinode_core::budget::QueryBudget;

    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    let thing = unfolded.label("Thing");
    let listing = QueryBudget::new(u64::MAX);
    let listed = LocalIndexStore::new(&unfolded.engine)
        .definitions_where(|_| true, &listing)
        .expect("list");
    assert_eq!(listed.len(), 1, "the lookup alone");
    let propose = |limit: u64| {
        let mut txn = unfolded.begin();
        txn.charge_writes_to(Some(std::sync::Arc::new(QueryBudget::new(limit))));
        propose_parts_txn(
            &unfolded.engine,
            &mut txn,
            GenerationId::from_raw(2_000),
            &[(thing, "Thing".to_string())],
            &ChangeScope::default(),
        )
    };

    let refused = propose(listing.memory_peak());
    assert!(
        matches!(&refused, Err(StoreError::Budget(_))),
        "{refused:?}"
    );
    let judged = propose(u64::MAX);
    assert!(
        matches!(&judged, Err(StoreError::PartsNotFolded { label, .. }) if *label == thing),
        "{judged:?}"
    );
}

/// A fold taking back the parts of one label leaves a change proposed on
/// another label in the same lookup to commit: the parts folded are gone and
/// the proposed ones stand. Bug prevented: the change lost its commit to the
/// fold of a change it has nothing to do with.
#[test]
fn a_proposed_change_stands_on_the_fold_of_another_label() {
    let (unfolded, holder) = Unfolded::above(unknown);
    holder.end();
    let other = unfolded.label("Other");
    let change = GenerationId::from_raw(2_000);
    let mut txn = unfolded.begin();
    propose_parts_txn(
        &unfolded.engine,
        &mut txn,
        change,
        &[(other, "Other".to_string())],
        &ChangeScope::default(),
    )
    .expect("propose");

    let refused = parking_lot::Mutex::new(Vec::new());
    assert_eq!(unfolded.fold(None, &refused).expect("folded"), 2);
    commit(&mut txn).expect("the fold changed nothing the proposal reads");

    let parts = unfolded.parts();
    assert_eq!(parts.len(), 2, "{parts:?}");
    assert!(
        parts
            .iter()
            .all(|p| p.label == other && p.operation == change),
        "{parts:?}"
    );
}

/// A real change of an index between the publication's read of it and its
/// commit refuses the publication, for the lookup and for a B-tree index
/// alike, and that change stands.
#[test]
fn a_proposed_change_is_refused_by_another_change_of_its_index() {
    for of_lookup in [true, false] {
        let (unfolded, holder) = Unfolded::above(unknown);
        holder.end();
        let refused = parking_lot::Mutex::new(Vec::new());
        unfolded.fold(None, &refused).expect("folded");
        let title = unfolded.with_title_index(false);
        let thing = unfolded.label("Thing");
        let id = if of_lookup {
            unfolded.lookup.id
        } else {
            title.id
        };
        let read = unfolded.stored(id).expect("the index");
        let mut rebuilt = read.clone();
        rebuilt.generation = GenerationId::from_raw(4_000);
        let mut proposed = read.clone();
        proposed.propose_parts(
            thing,
            GenerationId::from_raw(4_000),
            GenerationId::from_raw(4_001),
            GenerationId::from_raw(4_002),
        );
        for change in [Some(rebuilt), Some(proposed), None] {
            unfolded.put(&read);
            let mut txn = unfolded.begin();
            propose_parts_txn(
                &unfolded.engine,
                &mut txn,
                GenerationId::from_raw(2_000),
                &[(thing, "Thing".to_string())],
                &ChangeScope::default(),
            )
            .expect("propose");
            match &change {
                Some(changed) => unfolded.put(changed),
                None => {
                    let mut drops = unfolded.begin();
                    LocalIndexStore::new(&unfolded.engine)
                        .delete_definition_txn(&mut drops, &read)
                        .expect("stage the drop");
                    commit(&mut drops).expect("drop");
                }
            }

            let outcome = commit(&mut txn);

            assert!(
                matches!(
                    outcome,
                    Err(CommitError::Conflict(_) | CommitError::RevisionMismatch { .. })
                ),
                "{change:?}: {outcome:?}"
            );
            assert_eq!(unfolded.stored(id), change);
        }
    }
}
