use super::*;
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
            engine: &self.engine,
            oracle: Some(&self.oracle),
            stop,
            registry: None,
            dropped: None,
            page: 16,
            page_bytes: 1 << 20,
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

    /// Whether a thread waits for a commit in flight, asked until one does or
    /// `ended` says none will.
    fn waits(&self, ended: impl Fn() -> bool) -> bool {
        loop {
            if self.engine.pending_commits().wake_waiters() > 0 {
                return true;
            }
            if ended() {
                return false;
            }
            std::thread::yield_now();
        }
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
