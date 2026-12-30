use std::time::Duration;

use super::*;
use coordinode_core::graph::node::{NodeRecord, encode_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_query::index::{GenerationId, IndexDescriptor, IndexId, VectorIndexConfig};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::partition::Partition;
use coordinode_vector::storage::lsm_backed::LsmVectorTier;
use coordinode_vector::storage::{VectorTierError, VectorTierHandle, VectorTierStorage};

const SHARD: u16 = 1;

/// A dictionary fixed for the test: the worker only reads bindings.
struct FixedFields(coordinode_core::graph::intern::FieldInterner);

impl FieldRegistrar for FixedFields {
    fn register(
        &self,
        names: &[&str],
        _stop: Option<&coordinode_core::budget::QueryBudget>,
    ) -> Result<Vec<u32>, coordinode_core::graph::intern::DictionaryError> {
        names
            .iter()
            .map(|n| {
                self.0.lookup(n).ok_or_else(|| {
                    coordinode_core::graph::intern::DictionaryError::Registration(
                        "fixed dictionary".into(),
                    )
                })
            })
            .collect()
    }

    fn adopt(
        &self,
        _: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), coordinode_core::graph::intern::DictionaryError> {
        Err(
            coordinode_core::graph::intern::DictionaryError::Registration(
                "fixed dictionary".into(),
            ),
        )
    }

    fn view(
        &self,
    ) -> Result<
        coordinode_core::graph::intern::FieldInterner,
        coordinode_core::graph::intern::DictionaryError,
    > {
        Ok(self.0.clone())
    }
}

struct Fixture {
    engine: Arc<StorageEngine>,
    registry: Arc<VectorIndexRegistry>,
    fields: Arc<FixedFields>,
    field: u32,
    /// The catalog identity of `Item`, the indexed label.
    item: coordinode_core::schema::label_id::LabelId,
    _dir: tempfile::TempDir,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    // Oracle-backed, as every deployment's engine: an apply lands at its
    // commit timestamp, which is what the freshness watermark is in.
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new()),
        )
        .unwrap(),
    );
    let registry = Arc::new(VectorIndexRegistry::new());
    registry.register(
        IndexDescriptor::hnsw(
            "item_emb",
            "Item",
            "embedding",
            VectorIndexConfig {
                dimensions: 4,
                metric: coordinode_core::graph::types::VectorMetric::L2,
                m: 8,
                ef_construction: 32,
                quantization: coordinode_vector::hnsw::QuantizationCodec::None,
                offload_vectors: false,
                ef_search: None,
                rerank_candidates: None,
            },
        )
        .bind(IndexId::from_raw(1), GenerationId::from_raw(1)),
    );
    let mut interner = coordinode_core::graph::intern::FieldInterner::new();
    let field = interner.intern("embedding");
    let item = coordinode_modality::LocalSchemaStore::new(&engine)
        .bind_label("Item")
        .unwrap();
    Fixture {
        engine,
        registry,
        fields: Arc::new(FixedFields(interner)),
        field,
        item,
        _dir: dir,
    }
}

/// [`fixture`] over an engine whose snapshot steps behind a commit in flight
/// at once, with the oracle its commits take their timestamps from.
fn fixture_with_commits_in_flight() -> (
    Fixture,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
) {
    let dir = tempfile::tempdir().unwrap();
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&oracle),
        )
        .unwrap(),
    );
    engine.set_snapshot_wait_ms(0);
    // The indexed label is bound in this engine's catalog, not the fixture's.
    let item = coordinode_modality::LocalSchemaStore::new(&engine)
        .bind_label("Item")
        .unwrap();
    let fx = Fixture {
        engine,
        item,
        _dir: dir,
        ..fixture()
    };
    (fx, oracle)
}

impl Fixture {
    /// The freshness watermark of the test's index.
    fn watermark(&self) -> u64 {
        self.registry
            .health_snapshot("Item", "embedding")
            .and_then(|h| h.indexed_hlc())
            .unwrap_or(0)
    }

    /// Wait until the watermark reaches `ts`, for at most five seconds;
    /// the watermark then.
    fn await_watermark(&self, ts: u64) -> u64 {
        for _ in 0..100 {
            if self.watermark() >= ts {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.watermark()
    }

    /// Apply `mutations` locally at `commit_ts`, a unit of the store's
    /// namespace.
    fn apply_at(&self, commit_ts: u64, mutations: Vec<Mutation>) {
        self.engine
            .apply_proposal_at(
                &coordinode_storage::engine::scope::store_unit(mutations),
                commit_ts,
            )
            .unwrap();
    }

    fn put_item(&self, id: u64, x: f32) -> Mutation {
        let mut record = NodeRecord::new(self.item);
        record
            .props
            .insert(self.field, Value::Vector(vec![x, 0.0, 0.0, 0.0]));
        Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(id)),
            value: record.to_msgpack().unwrap(),
        }
    }

    /// Apply `mutations` as Raft entry `index` at commit timestamp `index`, a
    /// unit of the store's namespace.
    fn apply(&self, index: u64, mutations: &[Mutation]) {
        let unit = coordinode_storage::engine::scope::store_unit(mutations.iter().cloned());
        self.engine
            .apply_raft_proposal(&unit, index, index, 0, |_| false)
            .unwrap();
    }

    fn spawn(&self, capacity: usize) -> VectorIndexWorker {
        let applied = self
            .engine
            .subscribe_applied_retained(Partition::Node, capacity);
        let coverage = Arc::new(coordinode_query::index::IndexCoverage::new(
            applied.position(),
        ));
        self.registry.set_coverage(Arc::clone(&coverage));
        VectorIndexWorker::spawn(
            Arc::clone(&self.engine),
            applied,
            Arc::clone(&self.registry),
            Arc::clone(&self.fields) as Arc<dyn FieldRegistrar>,
            coverage,
            SHARD,
        )
    }

    fn indexed(&self) -> usize {
        let handle = self.registry.get("Item", "embedding").unwrap();
        handle.read().map(|h| h.len()).unwrap_or(0)
    }

    /// Wait until the index holds `n` nodes, up to five seconds.
    fn await_indexed(&self, n: usize) -> usize {
        self.await_indexed_for(n, 100)
    }

    /// Wait until the index holds `n` nodes, up to `polls` × 50 ms.
    fn await_indexed_for(&self, n: usize, polls: usize) -> usize {
        for _ in 0..polls {
            if self.indexed() == n {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.indexed()
    }
}

/// Entries applied after the worker started reach the index, and the
/// freshness watermark covers the last one's commit timestamp.
#[test]
fn applied_entries_reach_the_index() {
    let fx = fixture();
    let worker = fx.spawn(1024);

    for id in 1..=20u64 {
        fx.apply(id, &[fx.put_item(id, id as f32)]);
    }

    let indexed = fx.await_indexed(20);
    let watermark = || {
        fx.registry
            .health_snapshot("Item", "embedding")
            .and_then(|h| h.indexed_hlc())
            .unwrap_or(0)
    };
    for _ in 0..100 {
        if watermark() >= 20 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    worker.shutdown();
    assert_eq!(indexed, 20, "every applied node reaches the index");
    assert!(
        watermark() >= 20,
        "the watermark covers the last applied entry: {}",
        watermark()
    );
    let handle = fx.registry.get("Item", "embedding").unwrap();
    let nearest = handle
        .read()
        .unwrap()
        .search(&[5.0, 0.0, 0.0, 0.0], 1)
        .unwrap();
    assert_eq!(nearest.first().map(|r| r.id), Some(5));
}

/// An applied deletion takes the node out of the index, and an applied write
/// that strips the vector does too; the other nodes stay.
#[test]
fn applied_deletions_leave_the_index() {
    let fx = fixture();
    let worker = fx.spawn(1024);
    for id in 1..=5u64 {
        fx.apply(id, &[fx.put_item(id, id as f32)]);
    }
    assert_eq!(fx.await_indexed(5), 5);

    fx.apply(
        6,
        &[Mutation::Delete {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(3)),
        }],
    );
    fx.apply(
        7,
        &[Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(4)),
            value: NodeRecord::new(fx.item).to_msgpack().unwrap(),
        }],
    );

    let indexed = fx.await_indexed(3);
    worker.shutdown();
    assert_eq!(indexed, 3, "the deleted and the stripped node left");
    let handle = fx.registry.get("Item", "embedding").unwrap();
    let graph = handle.read().unwrap();
    for id in [1u64, 2, 5] {
        assert!(graph.contains(id), "node {id} left the index");
    }
}

/// A store replaced by a snapshot is read afresh: the nodes it holds reach
/// the index though no entry carried them.
#[test]
fn a_snapshot_installed_is_rebuilt_from_the_store() {
    let fx = fixture();
    let worker = fx.spawn(1024);

    // Written into the store outside the applies and the commits, as an
    // installed snapshot writes it, with no event per key; then the install
    // is recorded.
    for id in 1..=5u64 {
        fx.engine
            .apply_mutation(&fx.put_item(id, id as f32))
            .unwrap();
    }
    fx.engine.reset_raft_coverage(6, &[]).unwrap();

    let indexed = fx.await_indexed(5);
    // The rebuild inserts the nodes before it hands the index back as
    // ready: stopping the worker as soon as the fifth is in can cancel it
    // in between.
    let ready = || {
        fx.registry
            .health_snapshot("Item", "embedding")
            .is_some_and(|h| h.is_ready())
    };
    for _ in 0..100 {
        if ready() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let ready = ready();
    worker.shutdown();
    assert_eq!(indexed, 5, "the snapshot's nodes are indexed");
    assert!(ready, "the rebuilt index is ready again");
}

/// Entries keep applying for the whole length of an index build and after
/// it: each one is in the index at the end, whether the build folded it
/// (applied while the build watched) or the worker inserted it (applied after
/// the build handed the index over). An entry applied as the build stops
/// watching used to fall between the two.
#[test]
fn every_entry_applied_across_a_build_reaches_the_index() {
    let fx = fixture();
    // Enough nodes that the build is still scanning when the applies start.
    for id in 1..=3000u64 {
        fx.engine
            .apply_proposal_at(
                &coordinode_storage::engine::scope::store_unit([fx.put_item(id, id as f32)]),
                id,
            )
            .unwrap();
    }
    let worker = fx.spawn(1024);
    let hnsw = fx.registry.get("Item", "embedding").unwrap();
    let health = fx.registry.health_handle("Item", "embedding").unwrap();
    health.report_rebuild_progress(0.0, 0);
    let token = fx.registry.new_build_token();
    let carriers = coordinode_query::index::membership::LabelCarriers::stored_only(fx.item);

    let mut next = 100_000u64;
    std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            VectorBuild {
                engine: &fx.engine,
                token: &token,
                shard_id: SHARD,
                targets: &[BuildTarget {
                    hnsw: hnsw.as_ref(),
                    health: health.as_ref(),
                    label: "Item",
                    carriers: Some(&carriers),
                    field_id: fx.field,
                    tier: None,
                }],
            }
            .run()
        });
        // Bounded so the worker can catch up in the test's time.
        while !build.is_finished() && next < 120_000 {
            fx.apply(next, &[fx.put_item(next, next as f32)]);
            next += 1;
        }
        build.join().unwrap().unwrap();
    });
    // And a stretch after it, maintained by the worker alone.
    for _ in 0..200 {
        fx.apply(next, &[fx.put_item(next, next as f32)]);
        next += 1;
    }

    let expected = 3000 + usize::try_from(next - 100_000).unwrap();
    let indexed = fx.await_indexed_for(expected, 1200);
    worker.shutdown();
    let graph = hnsw.read().unwrap();
    let missing: Vec<u64> = (100_000..next).filter(|&id| !graph.contains(id)).collect();
    assert!(missing.is_empty(), "applied but not indexed: {missing:?}");
    assert_eq!(indexed, expected);
}

/// A field dictionary that can be made unreadable, as a store that cannot be
/// read for a while leaves it.
struct FlakyFields {
    inner: FixedFields,
    failing: std::sync::atomic::AtomicBool,
    /// How many times a view was asked for while failing.
    refused: std::sync::atomic::AtomicUsize,
}

impl FieldRegistrar for FlakyFields {
    fn register(
        &self,
        names: &[&str],
        stop: Option<&coordinode_core::budget::QueryBudget>,
    ) -> Result<Vec<u32>, coordinode_core::graph::intern::DictionaryError> {
        self.inner.register(names, stop)
    }

    fn adopt(
        &self,
        bindings: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), coordinode_core::graph::intern::DictionaryError> {
        self.inner.adopt(bindings)
    }

    fn view(
        &self,
    ) -> Result<
        coordinode_core::graph::intern::FieldInterner,
        coordinode_core::graph::intern::DictionaryError,
    > {
        use std::sync::atomic::Ordering::SeqCst;
        if self.failing.load(SeqCst) {
            self.refused.fetch_add(1, SeqCst);
            return Err(
                coordinode_core::graph::intern::DictionaryError::Registration("unavailable".into()),
            );
        }
        self.inner.view()
    }
}

/// A round the worker could neither fold nor rebuild advances nothing: not
/// the freshness watermark, and not the released position when a later
/// round folds, which would release the failed events with its own and
/// leave their node to an index that never took it.
#[test]
fn a_failed_fold_advances_neither_the_watermark_nor_the_release() {
    use std::sync::atomic::Ordering::SeqCst;

    let fx = fixture();
    let fields = Arc::new(FlakyFields {
        inner: FixedFields(fx.fields.0.clone()),
        failing: std::sync::atomic::AtomicBool::new(true),
        refused: std::sync::atomic::AtomicUsize::new(0),
    });
    let applied = fx.engine.subscribe_applied_retained(Partition::Node, 1024);
    let coverage = Arc::new(coordinode_query::index::IndexCoverage::new(
        applied.position(),
    ));
    fx.registry.set_coverage(Arc::clone(&coverage));
    let worker = VectorIndexWorker::spawn(
        Arc::clone(&fx.engine),
        applied,
        Arc::clone(&fx.registry),
        Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
        Arc::clone(&coverage),
        SHARD,
    );
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        for _ in 0..12_000 {
            if done() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(done(), "never: {what}");
    };
    let watermark = || {
        fx.registry
            .health_snapshot("Item", "embedding")
            .and_then(|h| h.indexed_hlc())
    };

    // The fold and the rebuild after it both fail.
    fx.apply(1, &[fx.put_item(1, 1.0)]);
    wait("the fold and its rebuild were refused", &|| {
        fields.refused.load(SeqCst) >= 2
    });
    assert_eq!(
        watermark(),
        Some(0),
        "the watermark claims a write the index does not hold"
    );

    fields.failing.store(false, SeqCst);
    fx.apply(2, &[fx.put_item(2, 2.0)]);
    wait("the second write is folded", &|| {
        !coverage.delta(SHARD).contains(NodeId::from_raw(2))
    });
    let indexed = fx
        .registry
        .get("Item", "embedding")
        .unwrap()
        .read()
        .unwrap()
        .contains(1);
    worker.shutdown();
    assert!(
        indexed || coverage.delta(SHARD).contains(NodeId::from_raw(1)),
        "node 1 is neither in the index nor answered from the store"
    );
}

/// The freshness watermark is a read-your-writes fence: a writer whose
/// commit is at or below it is served an index holding that write. A commit
/// that took its timestamp first and lands after a later one must not be
/// covered by the later one's: the watermark stays below it until it has
/// landed and the worker has folded it.
#[test]
fn the_watermark_stays_below_a_commit_still_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&oracle),
        )
        .unwrap(),
    );
    // A snapshot steps behind a commit in flight at once.
    engine.set_snapshot_wait_ms(0);
    // The indexed label is bound in this engine's catalog, not the fixture's.
    let item = coordinode_modality::LocalSchemaStore::new(&engine)
        .bind_label("Item")
        .unwrap();
    let fx = Fixture {
        engine,
        item,
        ..fixture()
    };
    let worker = fx.spawn(1024);
    let watermark = || {
        fx.registry
            .health_snapshot("Item", "embedding")
            .and_then(|h| h.indexed_hlc())
            .unwrap_or(0)
    };

    // The early commit has its timestamp and holds its key, not yet landed.
    let early_key = encode_node_key(SHARD, NodeId::from_raw(5));
    let (early, admission) = fx
        .engine
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(fx.engine.tree_id(Partition::Node), early_key)],
            Vec::new(),
            None,
        )
        .expect("admit the early commit");
    // A later commit lands and is folded.
    let late = oracle.next().as_raw();
    fx.engine
        .apply_proposal_at(
            &coordinode_storage::engine::scope::store_unit([fx.put_item(1, 1.0)]),
            late,
        )
        .unwrap();
    assert_eq!(fx.await_indexed(1), 1);
    // Give a wrongly advanced watermark the time to show.
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        watermark() < early,
        "the watermark {} covers the commit at {early}, which has not landed",
        watermark()
    );

    fx.engine
        .apply_proposal_at(
            &coordinode_storage::engine::scope::store_unit([fx.put_item(5, 5.0)]),
            early,
        )
        .unwrap();
    drop(admission);
    // Another commit wakes the worker after the early one is visible.
    let after = oracle.next().as_raw();
    fx.engine
        .apply_proposal_at(
            &coordinode_storage::engine::scope::store_unit([fx.put_item(6, 6.0)]),
            after,
        )
        .unwrap();
    assert_eq!(fx.await_indexed(3), 3);
    for _ in 0..100 {
        if watermark() >= late {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    worker.shutdown();
    assert!(
        watermark() >= late,
        "the watermark never covered the commits that landed: {}",
        watermark()
    );
}

/// A commit folded while its registration is still held keeps the watermark
/// below it until it withdraws, and its withdrawal alone, with no write after
/// it, brings the watermark up to it: the last write before a quiet spell is
/// not left uncovered until the next one.
#[test]
fn the_watermark_reaches_a_folded_commit_when_it_withdraws() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let worker = fx.spawn(1024);

    // The commit holds its registration across its apply, as a commit does
    // until its proposer is answered.
    let key = encode_node_key(SHARD, NodeId::from_raw(7));
    let (commit, admission) = fx
        .engine
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(fx.engine.tree_id(Partition::Node), key)],
            Vec::new(),
            None,
        )
        .expect("admit the commit");
    fx.apply_at(commit, vec![fx.put_item(7, 7.0)]);
    assert_eq!(fx.await_indexed(1), 1, "the commit is folded");
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        fx.watermark() < commit,
        "the watermark {} covers the commit at {commit} while it is in flight",
        fx.watermark()
    );

    drop(admission);
    let reached = fx.await_watermark(commit);
    worker.shutdown();
    assert!(
        reached >= commit,
        "the watermark {reached} stays below the commit at {commit} after it withdrew"
    );
}

/// The watermark owes the highest commit any round folded until it reaches
/// it, whatever rounds come after: a lower commit folded by a later round
/// and withdrawn first does not settle what a higher one still in flight
/// owes. The higher one's withdrawal, with no write after it, brings the
/// watermark up to it.
#[test]
fn the_watermark_owes_the_highest_commit_folded_across_rounds() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let worker = fx.spawn(1024);
    let admit = |id: u64| {
        fx.engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                vec![(
                    fx.engine.tree_id(Partition::Node),
                    encode_node_key(SHARD, NodeId::from_raw(id)),
                )],
                Vec::new(),
                None,
            )
            .expect("admit")
    };
    let (low, low_admission) = admit(8);
    let (high, high_admission) = admit(9);
    assert!(low < high);

    // The higher commit lands and is folded by a round of its own, then the
    // lower one by the next round.
    fx.apply_at(high, vec![fx.put_item(9, 9.0)]);
    assert_eq!(fx.await_indexed(1), 1, "the higher commit is folded");
    fx.apply_at(low, vec![fx.put_item(8, 8.0)]);
    assert_eq!(fx.await_indexed(2), 2, "the lower commit is folded");

    // The lower one withdraws first: the cut now stops below the higher.
    drop(low_admission);
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        fx.watermark() < high,
        "the watermark {} covers the commit at {high} while it is in flight",
        fx.watermark()
    );

    drop(high_admission);
    let reached = fx.await_watermark(high);
    worker.shutdown();
    assert!(
        reached >= high,
        "the watermark {reached} stays below the commit at {high} after it withdrew"
    );
}

/// An entry staged and not yet published keeps every entry staged after it
/// from being handed to the worker, though their writes are visible and
/// their commits no longer in flight. The watermark does not pass over such
/// an entry while the worker catches up with a withdrawal: a complete cut
/// above it says the entry landed, not that the worker folded it.
#[test]
fn the_watermark_does_not_pass_an_entry_held_back_from_the_worker() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let fx = Arc::new(fx);
    let worker = fx.spawn(1024);
    let admit = |id: u64| {
        fx.engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                vec![(
                    fx.engine.tree_id(Partition::Node),
                    encode_node_key(SHARD, NodeId::from_raw(id)),
                )],
                Vec::new(),
                None,
            )
            .expect("admit")
    };
    // Timestamps in order: the owed commit, the one held back, the one past.
    let (owed, owed_admission) = admit(1);
    let held_back = oracle.next().as_raw();
    let (landing, landing_admission) = admit(3);
    assert!(owed < held_back && held_back < landing);

    // The owed commit is folded while still in flight.
    fx.apply_at(owed, vec![fx.put_item(1, 1.0)]);
    assert_eq!(fx.await_indexed(1), 1, "the owed commit is folded");

    // The landing commit stops between its write and its publication, so
    // every entry staged after it waits behind it.
    let landing_thread = Arc::new(std::sync::OnceLock::<std::thread::ThreadId>::new());
    let (paused_tx, paused_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    {
        let landing_thread = Arc::clone(&landing_thread);
        fx.engine.pause_applies_after_write(Arc::new(move || {
            if landing_thread.get() == Some(&std::thread::current().id()) {
                let _ = paused_tx.send(());
                let _ = go_rx.lock().expect("go").recv();
            }
        }));
    }
    let landing_apply = {
        let fx = Arc::clone(&fx);
        let landing_thread = Arc::clone(&landing_thread);
        std::thread::spawn(move || {
            let _ = landing_thread.set(std::thread::current().id());
            fx.apply_at(landing, vec![fx.put_item(3, 3.0)]);
        })
    };
    paused_rx.recv().expect("the landing commit paused");

    // The held-back commit lands, visible and out of flight, behind it.
    fx.apply_at(held_back, vec![fx.put_item(2, 2.0)]);

    // The owed commit withdraws: the cut rises to just below the landing
    // one, above the held-back commit no round has folded.
    drop(owed_admission);
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        fx.watermark() < held_back,
        "the watermark {} covers the commit at {held_back}, which the worker was never handed",
        fx.watermark()
    );

    // Released, both are handed out and folded; the landing commit's
    // withdrawal brings the watermark up to it.
    drop(go_tx);
    landing_apply.join().expect("the landing apply");
    assert_eq!(fx.await_indexed(3), 3, "every commit is folded");
    drop(landing_admission);
    let reached = fx.await_watermark(landing);
    worker.shutdown();
    assert!(
        reached >= landing,
        "the watermark {reached} stays below the commit at {landing}"
    );
}

/// A worker that falls behind its queue loses no node: the applies drop the
/// events it could not take and it rebuilds from the store, which holds them.
#[test]
fn a_worker_behind_its_queue_rebuilds_and_loses_nothing() {
    let fx = fixture();
    // Hold the index's write lock so the worker stalls on its first fold
    // while the applies overflow its one-slot queue.
    let handle = fx.registry.get("Item", "embedding").unwrap();
    let held = handle.write().unwrap();
    let worker = fx.spawn(1);
    for id in 1..=50u64 {
        fx.apply(id, &[fx.put_item(id, id as f32)]);
    }
    drop(held);

    let indexed = fx.await_indexed(50);
    worker.shutdown();
    assert_eq!(
        indexed, 50,
        "every node is indexed despite the dropped events"
    );
}

/// `Item`'s carriers in force, and with the change that makes `Task` imply
/// it, which [`propose_task_as_item`] publishes.
type Carriers = (Option<LabelCarriers>, Option<LabelCarriers>);

/// Declare `Task`, which does not imply `Item`.
fn declare_task(fx: &Fixture) -> (LabelId, Carriers) {
    use coordinode_core::schema::definition::{LabelSchema, PlacementPolicy};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    let schemas = LocalSchemaStore::new(&fx.engine);
    schemas
        .save_label(&LabelSchema::new("Task", PlacementPolicy::NodeId))
        .unwrap();
    let task = schemas.bind_label("Task").unwrap();
    let before = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    let after = before.clone().map(|c| LabelCarriers {
        implying: vec![task],
        ..c
    });
    (task, (before, after))
}

/// Publish the candidate that makes `Task` imply `Item`.
fn propose_task_as_item(fx: &Fixture) {
    use coordinode_core::schema::definition::{LabelCandidate, LabelSchema, PlacementPolicy};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    let mut task = LabelSchema::new("Task", PlacementPolicy::NodeId);
    task.set_candidate(LabelCandidate {
        properties: Default::default(),
        mode: task.mode,
        implies: Some(vec!["Item".into()]),
        operation: GenerationId::from_raw(40),
    });
    task.schema_revision = 2;
    LocalSchemaStore::new(&fx.engine).save_label(&task).unwrap();
}

/// Make `Task` imply `Item`, in force at once.
fn put_task_as_item_in_force(fx: &Fixture) {
    use coordinode_core::schema::definition::{LabelSchema, PlacementPolicy};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    let mut task = LabelSchema::new("Task", PlacementPolicy::NodeId);
    task.set_implies(vec!["Item".into()]);
    task.schema_revision = 2;
    LocalSchemaStore::new(&fx.engine).save_label(&task).unwrap();
}

/// The write of node `id` of the type `task`, holding a vector.
fn put_task(fx: &Fixture, task: LabelId, id: u64) -> Mutation {
    let mut record = NodeRecord::new(task);
    record
        .props
        .insert(fx.field, Value::Vector(vec![id as f32, 0.0, 0.0, 0.0]));
    Mutation::Put {
        partition: PartitionId::Node,
        key: encode_node_key(SHARD, NodeId::from_raw(id)),
        value: record.to_msgpack().unwrap(),
    }
}

/// A worker over `fx` whose subscription queues `capacity` events, with what
/// nudges it and what it released.
fn spawn_watched(
    fx: &Fixture,
    capacity: usize,
) -> (
    VectorIndexWorker,
    coordinode_storage::engine::applied::AppliedNudge,
    Arc<IndexCoverage>,
) {
    let applied = fx
        .engine
        .subscribe_applied_retained(Partition::Node, capacity);
    let nudge = applied.nudger();
    let coverage = Arc::new(IndexCoverage::new(applied.position()));
    fx.registry.set_coverage(Arc::clone(&coverage));
    let worker = VectorIndexWorker::spawn(
        Arc::clone(&fx.engine),
        applied,
        Arc::clone(&fx.registry),
        Arc::clone(&fx.fields) as Arc<dyn FieldRegistrar>,
        Arc::clone(&coverage),
        SHARD,
    );
    (worker, nudge, coverage)
}

/// The next round, held between its events being taken and folded until this
/// is dropped.
struct HeldRound {
    taken: std::sync::mpsc::Receiver<()>,
    _release: std::sync::mpsc::Sender<()>,
}

impl HeldRound {
    fn next() -> Self {
        let (says, taken) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        *BEFORE_FOLD.lock() = Some(Box::new(move || {
            says.send(()).expect("the test waits for it");
            assert!(released.recv().is_err());
        }));
        Self {
            taken,
            _release: release,
        }
    }

    /// The worker took the round and is held.
    fn reached(&self, what: &str) {
        let taken = self.taken.recv_timeout(Duration::from_secs(60));
        assert_eq!(taken, Ok(()), "never: {what}");
    }
}

/// The worker's claims of a cut at or past a commit, each held after it was
/// made and before the worker does anything else, until this is dropped.
struct HeldClaim {
    made: std::sync::mpsc::Receiver<()>,
    _release: std::sync::mpsc::Sender<()>,
}

impl HeldClaim {
    fn at(commit: u64) -> Self {
        let (says, made) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        *AFTER_CLAIM.lock() = Some(Box::new(move |cut| {
            // Nobody listens once the test let the claims go.
            if cut >= commit && says.send(()).is_ok() {
                assert!(released.recv().is_err());
            }
        }));
        Self {
            made,
            _release: release,
        }
    }

    /// Whether the worker made such a claim, and is held.
    fn reached(&self) -> bool {
        self.made.recv_timeout(Duration::from_secs(60)).is_ok()
    }
}

/// Wait until `done` holds, failing the test after a minute.
fn eventually(what: &str, done: impl Fn() -> bool) {
    for _ in 0..12_000 {
        if done() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(done(), "never: {what}");
}

/// Writes that keep coming never leave the worker's queue empty, and a wait
/// looks at a nudge only then. A change of the catalog told of while more
/// writes are queued is followed before the next round of them is folded, and
/// that round is folded after it. Before, the change waited for a pause in
/// the writes, and its certification with it.
#[test]
fn a_change_of_the_catalog_is_followed_between_rounds_of_writes() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (task, (before, after)) = declare_task(&fx);
    fx.registry
        .record_built("Item", "embedding", before.clone());
    let first = HeldRound::next();
    let (worker, nudge, coverage) = spawn_watched(&fx, 1024);

    fx.apply_at(oracle.next().as_raw(), vec![fx.put_item(1, 1.0)]);
    first.reached("the first round");
    // Drawn once the first round took its cut, which is then below it.
    let late = oracle.next().as_raw();
    fx.apply_at(late, vec![fx.put_item(2, 2.0), put_task(&fx, task, 3)]);
    propose_task_as_item(&fx);
    nudge.nudge();
    let second = HeldRound::next();
    drop(first);

    second.reached("the second round");
    assert_eq!(
        fx.registry.held("Item", "embedding"),
        Some(Held {
            base: Some(before),
            candidate: Some((after, true)),
        }),
        "the change is followed while a write is still queued"
    );
    assert!(
        coverage.delta(SHARD).contains(NodeId::from_raw(2)),
        "following the change releases no write the index does not hold"
    );
    assert!(
        fx.watermark() < late,
        "nor does it claim the commit at {late}: the watermark is {}",
        fx.watermark()
    );

    drop(second);
    let indexed = fx.await_indexed(3);
    let reached = fx.await_watermark(late);
    worker.shutdown();
    assert_eq!(
        indexed, 3,
        "the write queued behind the change and the task it gains are indexed"
    );
    assert!(
        reached >= late,
        "the watermark {reached} stays below the commit at {late}, which is folded"
    );
}

/// An index filled before its label had an identity takes no member: a write
/// folded before the worker is told of the label is released and left out of
/// the graph, which the record of what the graph is filled for tells. The
/// nudge alone brings the write in, with nothing written after it: its commit
/// stays in flight throughout, so the watermark is never due past it and
/// gives the worker no reason of its own to look at the catalog.
#[test]
fn a_write_folded_before_its_label_is_followed_is_indexed_on_the_nudge() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let in_force = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    assert!(in_force.is_some(), "the label is bound");
    let (worker, nudge, coverage) = spawn_watched(&fx, 1024);
    settle_first_round(&fx, &oracle, &coverage);
    fx.registry.record_built("Item", "embedding", None);

    let (commit, admission) = admit_node(&fx, &oracle, 2);
    fx.apply_at(commit, vec![fx.put_item(2, 2.0)]);
    eventually("the write is released", || {
        !coverage.delta(SHARD).contains(NodeId::from_raw(2))
    });
    assert!(
        !fx.registry.holds("Item", "embedding", NodeId::from_raw(2)),
        "the graph takes no member of a label it was filled without"
    );
    assert_eq!(
        fx.registry.held("Item", "embedding"),
        Some(Held::built(None)),
        "and its record says so"
    );

    nudge.nudge();
    eventually("the graph is filled for the label", || {
        fx.registry.held("Item", "embedding") == Some(Held::built(in_force.clone()))
            && fx
                .registry
                .health_snapshot("Item", "embedding")
                .is_some_and(|health| health.is_ready())
    });
    assert!(
        fx.registry.holds("Item", "embedding", NodeId::from_raw(2)),
        "the write is in with no later one"
    );
    drop(admission);
    worker.shutdown();
}

/// Admit a commit writing node `id`, which stays in flight until the
/// admission is dropped: its timestamp and that admission.
fn admit_node<'f>(
    fx: &'f Fixture,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    id: u64,
) -> (u64, coordinode_storage::engine::pending::Admission<'f>) {
    fx.engine
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(
                fx.engine.tree_id(Partition::Node),
                encode_node_key(SHARD, NodeId::from_raw(id)),
            )],
            Vec::new(),
            None,
        )
        .expect("admit the commit")
}

/// Have the worker fold node 1 and claim it. The look at the catalog it
/// starts with is over by then, and it owes no claim: the next one is for a
/// later commit.
fn settle_first_round(
    fx: &Fixture,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    coverage: &IndexCoverage,
) {
    let first = oracle.next().as_raw();
    fx.apply_at(first, vec![fx.put_item(1, 1.0)]);
    eventually("the first round is claimed and released", || {
        fx.watermark() >= first && !coverage.delta(SHARD).contains(NodeId::from_raw(1))
    });
    assert_eq!(fx.indexed(), 1);
}

/// Build the index of `fx` under the carriers in force, held at `step` while
/// `during` runs.
fn build_held_at(
    fx: &Fixture,
    step: &parking_lot::Mutex<Option<coordinode_query::index::vector_build::BeforeTakeHook>>,
    during: impl FnOnce(),
) {
    let carriers = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    let hnsw = fx.registry.get("Item", "embedding").unwrap();
    let health = fx.registry.health_handle("Item", "embedding").unwrap();
    let (says, there) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *step.lock() = Some(Box::new(move |_| {
        says.send(()).expect("the test waits for it");
        assert!(released.recv().is_err());
    }));
    let token = fx.registry.new_build_token();
    std::thread::scope(|scope| {
        // Dropped on a panic below too, so the scope can join the build.
        let release = release;
        let build = scope.spawn(|| {
            VectorBuild {
                engine: &fx.engine,
                token: &token,
                shard_id: SHARD,
                targets: &[BuildTarget {
                    hnsw: hnsw.as_ref(),
                    health: health.as_ref(),
                    label: "Item",
                    carriers: carriers.as_ref(),
                    field_id: fx.field,
                    tier: None,
                }],
            }
            .run()
        });
        assert_eq!(there.recv_timeout(Duration::from_secs(60)), Ok(()));
        during();
        drop(release);
        build.join().unwrap().unwrap();
    });
}

/// An index being built, with the record of what it is filled for.
fn start_rebuilding(fx: &Fixture) {
    let carriers = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    fx.registry.record_built("Item", "embedding", carriers);
    let health = fx.registry.health_handle("Item", "embedding").unwrap();
    health.report_rebuild_progress(0.0, 0);
}

/// A write of a label the index was filled without is folded into nothing.
/// The freshness watermark covers it only once the graph holds it, and does
/// so with nothing written after and no word of the catalog.
#[test]
fn the_watermark_waits_for_the_index_to_be_filled_for_its_label() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (worker, _nudge, coverage) = spawn_watched(&fx, 1024);
    settle_first_round(&fx, &oracle, &coverage);
    fx.registry.record_built("Item", "embedding", None);

    let commit = oracle.next().as_raw();
    let claim = HeldClaim::at(commit);
    fx.apply_at(commit, vec![fx.put_item(2, 2.0)]);
    assert!(claim.reached(), "never: a claim past the commit");
    assert!(!fx.registry.holds("Item", "embedding", NodeId::from_raw(2)));
    assert!(
        fx.watermark() < commit,
        "the watermark {} covers the commit at {commit}, which the graph does not hold",
        fx.watermark()
    );

    drop(claim);
    let reached = fx.await_watermark(commit);
    // Read after the watermark: what it covers was in the graph before.
    let held = fx.registry.holds("Item", "embedding", NodeId::from_raw(2));
    worker.shutdown();
    assert!(
        reached >= commit,
        "the watermark {reached} stays below the commit at {commit} once it is indexed"
    );
    assert!(held, "the watermark covers a write the graph does not hold");
}

/// The same for a watermark raised by a withdrawal and by no event: a commit
/// folded while still in flight, of a type a change the index has not
/// followed made imply its label, is covered when it withdraws only once the
/// index followed the change. Nothing is written after, and the worker is
/// told of no change.
#[test]
fn a_withdrawal_covers_no_commit_the_index_does_not_hold() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (task, (before, after)) = declare_task(&fx);
    fx.registry.record_built("Item", "embedding", before);
    let (worker, _nudge, coverage) = spawn_watched(&fx, 1024);
    settle_first_round(&fx, &oracle, &coverage);

    // `Task` implies `Item` from here, which nothing tells the worker.
    put_task_as_item_in_force(&fx);
    let (commit, admission) = admit_node(&fx, &oracle, 3);
    fx.apply_at(commit, vec![put_task(&fx, task, 3)]);
    eventually("the task is released", || {
        !coverage.delta(SHARD).contains(NodeId::from_raw(3))
    });
    assert!(
        fx.watermark() < commit,
        "the watermark {} covers the commit at {commit}, still in flight",
        fx.watermark()
    );
    let claim = HeldClaim::at(commit);
    drop(admission);
    assert!(claim.reached(), "never: a claim past the commit");
    assert!(!fx.registry.holds("Item", "embedding", NodeId::from_raw(3)));
    assert!(
        fx.watermark() < commit,
        "the watermark {} covers the commit at {commit}, which the graph does not hold",
        fx.watermark()
    );

    drop(claim);
    let reached = fx.await_watermark(commit);
    let held = fx.registry.holds("Item", "embedding", NodeId::from_raw(3));
    let record = fx.registry.held("Item", "embedding");
    worker.shutdown();
    assert!(
        reached >= commit,
        "the watermark {reached} stays below the commit at {commit} once it is indexed"
    );
    assert!(held, "the watermark covers a write the graph does not hold");
    assert_eq!(record, Some(Held::built(after)), "the change is followed");
}

/// The worker leaves a write to the build that owns the index: until that
/// build folds it, the watermark does not cover it. Then it does, with
/// nothing written after.
#[test]
fn the_watermark_does_not_cover_a_write_left_to_a_build() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    start_rebuilding(&fx);
    let (worker, _nudge, _coverage) = spawn_watched(&fx, 1024);
    let commit = oracle.next().as_raw();
    let step = &coordinode_query::index::vector_build::BEFORE_HAND_OVER;
    build_held_at(&fx, step, || {
        let claim = HeldClaim::at(commit);
        fx.apply_at(commit, vec![fx.put_item(1, 1.0)]);
        assert!(claim.reached(), "never: a claim past the commit");
        assert!(
            !fx.registry.holds("Item", "embedding", NodeId::from_raw(1)),
            "the worker left the write to the build"
        );
        assert!(
            fx.watermark() < commit,
            "the watermark {} covers the commit at {commit}, which the graph does not hold",
            fx.watermark()
        );
    });
    let reached = fx.await_watermark(commit);
    worker.shutdown();
    assert!(
        reached >= commit,
        "the watermark {reached} stays below the commit at {commit} once it is indexed"
    );
    assert!(fx.registry.holds("Item", "embedding", NodeId::from_raw(1)));
}

/// A commit landing once a build folded what it watched, and before it turns
/// the index ready, is the worker's to fold and past the cut the build claims
/// itself. The worker's claim, made while the index is not ready, is not
/// lost: the index covers the commit once ready, with nothing written after.
#[test]
fn a_claim_made_before_the_index_turns_ready_stands_once_it_does() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    start_rebuilding(&fx);
    let (worker, _nudge, _coverage) = spawn_watched(&fx, 1024);
    let mut commit = 0;
    let step = &coordinode_query::index::vector_build::BEFORE_READY;
    build_held_at(&fx, step, || {
        commit = oracle.next().as_raw();
        let claim = HeldClaim::at(commit);
        fx.apply_at(commit, vec![fx.put_item(1, 1.0)]);
        assert!(claim.reached(), "never: a claim past the commit");
        assert!(
            fx.registry.holds("Item", "embedding", NodeId::from_raw(1)),
            "the worker folds the write itself"
        );
        assert!(
            fx.registry
                .health_snapshot("Item", "embedding")
                .is_some_and(|health| !health.is_ready()),
            "the claim comes before the index is ready"
        );
    });
    let reached = fx.await_watermark(commit);
    worker.shutdown();
    assert!(
        reached >= commit,
        "the watermark {reached} stays below the commit at {commit}, claimed before the index was ready"
    );
}

/// The build a reopen runs before the worker exists could not read the
/// catalog to check its claim, and leaves it. The worker is handed no event
/// of the data, which was all written before it subscribed, so it folded
/// nothing and owes nothing: its first look at the catalog publishes the
/// claim, up to the cut the build covered and no further.
#[test]
fn a_claim_a_build_could_not_check_is_published_without_a_write() {
    use std::sync::atomic::Ordering::SeqCst;
    let (fx, oracle) = fixture_with_commits_in_flight();
    let commit = oracle.next().as_raw();
    fx.apply_at(commit, vec![fx.put_item(1, 1.0)]);

    start_rebuilding(&fx);
    let carriers = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    let hnsw = fx.registry.get("Item", "embedding").unwrap();
    let health = fx.registry.health_handle("Item", "embedding").unwrap();
    let failing = &coordinode_query::index::vector_build::CLAIM_READS_FAILING;
    failing.store(2, SeqCst);
    VectorBuild {
        engine: &fx.engine,
        token: &fx.registry.new_build_token(),
        shard_id: SHARD,
        targets: &[BuildTarget {
            hnsw: hnsw.as_ref(),
            health: health.as_ref(),
            label: "Item",
            carriers: carriers.as_ref(),
            field_id: fx.field,
            tier: None,
        }],
    }
    .run()
    .unwrap();
    assert_eq!(failing.swap(0, SeqCst), 0, "both reads of the build failed");
    assert!(fx.registry.holds("Item", "embedding", NodeId::from_raw(1)));
    let left = health.claim_left().expect("the build leaves its claim");
    assert!(left >= commit, "it covers the write at {commit}: {left}");
    assert!(
        fx.watermark() < commit,
        "the watermark {} is raised by a claim nobody checked",
        fx.watermark()
    );

    let (worker, _nudge, _coverage) = spawn_watched(&fx, 1024);
    let reached = fx.await_watermark(commit);
    worker.shutdown();
    assert_eq!(
        reached, left,
        "the worker publishes the cut the build covered"
    );
}

/// The index follows a change, and the look that found it is spent. The queue
/// then overflows and the index is rebuilt, for the facts in force alone: the
/// change is followed again though the catalog did not move and nothing
/// nudges the worker. Before, the index never held the change again, and its
/// certification waited for good.
#[test]
fn a_change_followed_before_a_replacement_is_followed_after_the_rebuild() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (task, (before, after)) = declare_task(&fx);
    fx.registry
        .record_built("Item", "embedding", before.clone());
    propose_task_as_item(&fx);
    let followed = Some(Held {
        base: Some(before),
        candidate: Some((after, true)),
    });
    let first = HeldRound::next();
    let (worker, _nudge, coverage) = spawn_watched(&fx, 1);

    fx.apply_at(oracle.next().as_raw(), vec![fx.put_item(1, 1.0)]);
    first.reached("the first round");
    assert_eq!(
        fx.registry.held("Item", "embedding"),
        followed,
        "the change is followed"
    );
    // The first of these fills the queue, the second is dropped from it.
    fx.apply_at(oracle.next().as_raw(), vec![put_task(&fx, task, 3)]);
    let dropped = oracle.next().as_raw();
    fx.apply_at(dropped, vec![fx.put_item(2, 2.0)]);
    let second = HeldRound::next();
    drop(first);

    second.reached("the round the overflow replaces");
    assert!(
        coverage.delta(SHARD).contains(NodeId::from_raw(2)),
        "nothing is released before the rebuild"
    );
    assert!(
        fx.watermark() < dropped,
        "the watermark {} claims the commit at {dropped} before the rebuild",
        fx.watermark()
    );
    drop(second);
    eventually("the rebuild covers every write", || {
        !coverage.delta(SHARD).contains(NodeId::from_raw(2))
    });
    eventually("the change is followed again", || {
        fx.registry.held("Item", "embedding") == followed
    });
    let indexed = fx.await_indexed(3);
    let reached = fx.await_watermark(dropped);
    worker.shutdown();
    assert_eq!(indexed, 3, "both items and the task the change gains");
    assert!(
        reached >= dropped,
        "the watermark {reached} stays below the commit at {dropped}, which the rebuild covers"
    );
}

/// The look at the catalog a nudge asked for finds an index only a rebuild
/// brings to the facts in force, and that rebuild fails. The round that
/// rebuilds it later follows the change as well: the nudge is spent, and
/// nothing else would tell the worker of the change again.
#[test]
fn a_change_found_before_a_failed_rebuild_is_followed_after_the_next_one() {
    use std::sync::atomic::Ordering::SeqCst;
    let fx = fixture();
    let (_, (before, after)) = declare_task(&fx);
    propose_task_as_item(&fx);
    // Filled while the label had no identity: a rebuild alone brings it back.
    fx.registry.record_built("Item", "embedding", None);
    let fields = Arc::new(FlakyFields {
        inner: FixedFields(fx.fields.0.clone()),
        failing: std::sync::atomic::AtomicBool::new(true),
        refused: std::sync::atomic::AtomicUsize::new(0),
    });
    let applied = fx.engine.subscribe_applied_retained(Partition::Node, 1024);
    let coverage = Arc::new(IndexCoverage::new(applied.position()));
    fx.registry.set_coverage(Arc::clone(&coverage));
    let worker = VectorIndexWorker::spawn(
        Arc::clone(&fx.engine),
        applied,
        Arc::clone(&fx.registry),
        Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
        coverage,
        SHARD,
    );
    eventually("the rebuild is refused", || {
        fields.refused.load(SeqCst) >= 1
    });
    fields.failing.store(false, SeqCst);
    fx.apply(1, &[fx.put_item(1, 1.0)]);

    let followed = Some(Held {
        base: Some(before),
        candidate: Some((after, true)),
    });
    eventually("the change is followed after the rebuild", || {
        fx.registry.held("Item", "embedding") == followed
    });
    assert_eq!(fx.await_indexed(1), 1, "the write is indexed");
    worker.shutdown();
}

/// How long a worker that has nothing left to wake it is given to show that
/// it does no more.
const QUIET: Duration = Duration::from_millis(300);

/// A search of the index by a reader for whom `Item` has `carriers`.
fn search_as(fx: &Fixture, carriers: &Option<LabelCarriers>) {
    fx.registry
        .search(
            ("Item", "embedding"),
            coordinode_query::index::vector_registry::Reader::Of(carriers.as_ref()),
            &[1.0, 0.0, 0.0, 0.0],
            1,
            &mut coordinode_core::budget::Unmetered,
        )
        .expect("an evaluable query");
}

/// The one nudge that tells of a change is spent on a look at the catalog
/// that fails, once. The change is followed all the same, with nothing
/// written after and no other nudge. Before, it waited for the next write.
#[test]
fn one_failed_look_at_the_catalog_does_not_lose_the_change() {
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (_, (before, after)) = declare_task(&fx);
    fx.registry
        .record_built("Item", "embedding", before.clone());
    let (worker, nudge, coverage) = spawn_watched(&fx, 1024);
    settle_first_round(&fx, &oracle, &coverage);

    let mut fails = true;
    *LOOK_FAILS.lock() = Some(Box::new(move || std::mem::take(&mut fails)));
    propose_task_as_item(&fx);
    nudge.nudge();
    let followed = Some(Held {
        base: Some(before),
        candidate: Some((after, true)),
    });
    eventually("the change is followed", || {
        fx.registry.held("Item", "embedding") == followed
    });
    worker.shutdown();
}

/// The catalog stays unreadable for longer than the worker looks at it. Once
/// it reads again, a reader the index cannot answer brings the index to the
/// change: nothing is written after, and nothing else nudges the worker.
#[test]
fn a_reader_the_index_cannot_answer_has_a_failed_look_taken_again() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (_, (before, after)) = declare_task(&fx);
    fx.registry
        .record_built("Item", "embedding", before.clone());
    let (worker, nudge, coverage) = spawn_watched(&fx, 1024);
    settle_first_round(&fx, &oracle, &coverage);

    let failing = Arc::new(AtomicBool::new(true));
    let failed = Arc::new(AtomicUsize::new(0));
    *LOOK_FAILS.lock() = Some(Box::new({
        let (failing, failed) = (Arc::clone(&failing), Arc::clone(&failed));
        move || {
            let fails = failing.load(SeqCst);
            failed.fetch_add(usize::from(fails), SeqCst);
            fails
        }
    }));
    propose_task_as_item(&fx);
    nudge.nudge();
    eventually("the look fails", || failed.load(SeqCst) >= 1);
    std::thread::sleep(QUIET);
    failing.store(false, SeqCst);
    assert_eq!(
        fx.registry.held("Item", "embedding"),
        Some(Held::built(before.clone())),
        "the change is not followed yet"
    );

    let followed = Some(Held {
        base: Some(before),
        candidate: Some((after.clone(), true)),
    });
    eventually("the change is followed for its reader", || {
        search_as(&fx, &after);
        fx.registry.held("Item", "embedding") == followed
    });
    worker.shutdown();
}

/// A rebuild that could not read what it needs touched no index: once the
/// store reads again, a reader the index cannot answer has it taken again,
/// with nothing written after.
#[test]
fn a_reader_the_index_cannot_answer_has_an_unread_rebuild_taken_again() {
    use std::sync::atomic::Ordering::SeqCst;
    let fx = fixture();
    let in_force = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    fx.apply_at(1, vec![fx.put_item(1, 1.0)]);
    // Filled while the label had no identity: a rebuild alone brings it back.
    fx.registry.record_built("Item", "embedding", None);
    let fields = Arc::new(FlakyFields {
        inner: FixedFields(fx.fields.0.clone()),
        failing: std::sync::atomic::AtomicBool::new(true),
        refused: std::sync::atomic::AtomicUsize::new(0),
    });
    let applied = fx.engine.subscribe_applied_retained(Partition::Node, 1024);
    let coverage = Arc::new(IndexCoverage::new(applied.position()));
    fx.registry.set_coverage(Arc::clone(&coverage));
    let worker = VectorIndexWorker::spawn(
        Arc::clone(&fx.engine),
        applied,
        Arc::clone(&fx.registry),
        Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
        coverage,
        SHARD,
    );
    eventually("the rebuild is refused", || {
        fields.refused.load(SeqCst) >= 1
    });
    std::thread::sleep(QUIET);
    fields.failing.store(false, SeqCst);

    eventually("the index is filled for its reader", || {
        search_as(&fx, &in_force);
        fx.registry.held("Item", "embedding") == Some(Held::built(in_force.clone()))
            && fx.registry.holds("Item", "embedding", NodeId::from_raw(1))
    });
    worker.shutdown();
}

/// The scan a change is prepared from meets a stored vector the index does
/// not take. It is taken once for the change: neither the worker nor a reader
/// the index cannot answer has the nodes read again, which would end the same.
#[test]
fn a_reader_does_not_repeat_a_scan_the_index_refused() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    let (fx, oracle) = fixture_with_commits_in_flight();
    let (task, (before, after)) = declare_task(&fx);
    fx.registry
        .record_built("Item", "embedding", before.clone());
    let mut record = NodeRecord::new(task);
    // Of another dimension than the index declares.
    record.props.insert(fx.field, Value::Vector(vec![1.0, 0.0]));
    fx.apply_at(
        oracle.next().as_raw(),
        vec![Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(3)),
            value: record.to_msgpack().unwrap(),
        }],
    );
    propose_task_as_item(&fx);
    let scans = Arc::new(AtomicUsize::new(0));
    *SCAN_FAILS.lock() = Some(Box::new({
        let scans = Arc::clone(&scans);
        move || {
            scans.fetch_add(1, SeqCst);
            false
        }
    }));
    let (worker, _nudge, _coverage) = spawn_watched(&fx, 1024);
    eventually("the change is begun", || scans.load(SeqCst) >= 1);
    std::thread::sleep(QUIET);
    for _ in 0..5 {
        search_as(&fx, &after);
    }
    std::thread::sleep(QUIET);
    let held = fx.registry.held("Item", "embedding");
    worker.shutdown();
    assert_eq!(scans.load(SeqCst), 1, "the nodes were read again");
    assert_eq!(
        held,
        Some(Held {
            base: Some(before),
            candidate: Some((after, false)),
        }),
        "the index does not claim to hold the change"
    );
}

/// The engine's truth tier, counting what is stored.
struct CountedTier {
    inner: LsmVectorTier,
    property: u32,
    puts: std::sync::atomic::AtomicUsize,
}

impl CountedTier {
    /// The vector it has of node `id`.
    fn of(&self, id: u64) -> Option<Vec<f32>> {
        self.multi_get_f32(1, self.property, &[id])
            .unwrap()
            .remove(0)
    }

    fn puts(&self) -> usize {
        self.puts.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl VectorTierStorage for CountedTier {
    fn put_f32(&self, l: u32, p: u32, n: u64, v: &[f32]) -> Result<(), VectorTierError> {
        self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.put_f32(l, p, n, v)
    }

    fn multi_get_f32(
        &self,
        l: u32,
        p: u32,
        ids: &[u64],
    ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError> {
        self.inner.multi_get_f32(l, p, ids)
    }

    fn rewrites(&self) -> u64 {
        self.inner.rewrites()
    }
}

/// An index over the truth tier of a store with a journal of its own, which a
/// repair of the tier needs.
fn fixture_over_a_tier() -> (
    Fixture,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    Arc<CountedTier>,
) {
    let base = fixture();
    let dir = tempfile::tempdir().unwrap();
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.compaction_workers = 0;
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(StorageEngine::open_embedded(&config, Arc::clone(&oracle)).unwrap());
    let tier = Arc::new(CountedTier {
        inner: LsmVectorTier::new(Arc::clone(&engine)),
        property: base.field,
        puts: std::sync::atomic::AtomicUsize::new(0),
    });
    let registry = Arc::new(VectorIndexRegistry::new());
    registry.register_with_tier(
        base.registry.get_definition("Item", "embedding").unwrap(),
        Some(VectorTierHandle::new(tier.clone(), 1, base.field)),
    );
    let item = coordinode_modality::LocalSchemaStore::new(&engine)
        .bind_label("Item")
        .unwrap();
    let fx = Fixture {
        engine,
        registry,
        item,
        _dir: dir,
        ..base
    };
    (fx, oracle, tier)
}

/// A rebuild of the tree is no reason to write every vector again for good.
/// After one, the changes staged by its end are stored whatever the graph
/// holds; past them, a commit of another property of a node writes no vector,
/// as before it. Bug prevented: one repair, even a refused one, had every
/// later change of a node write its whole vector until the index was
/// registered again.
#[test]
fn a_change_of_another_property_stores_no_vector_once_a_repair_is_caught_up_with() {
    let (fx, oracle, tier) = fixture_over_a_tier();
    let in_force = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    fx.registry.record_built("Item", "embedding", in_force);
    let worker = fx.spawn(1024);
    let write = |note: i64| {
        let mut record = NodeRecord::new(fx.item);
        let vector = Value::Vector(vec![1.0, 0.0, 0.0, 0.0]);
        record.props.insert(fx.field, vector);
        record.props.insert(fx.field + 1, Value::Int(note));
        let ts = oracle.next().as_raw();
        fx.apply_at(
            ts,
            vec![Mutation::Put {
                partition: PartitionId::Node,
                key: encode_node_key(SHARD, NodeId::from_raw(1)),
                value: record.to_msgpack().unwrap(),
            }],
        );
        assert!(fx.await_watermark(ts) >= ts, "change {note} is not folded");
        tier.puts()
    };
    assert_eq!(write(1), 1);
    assert_eq!(write(2), 1, "the graph has the vector, and so the tier");

    empty_by_a_repair(&fx);
    assert_eq!(tier.of(1), None);
    assert_eq!(write(3), 2, "the tier may have another than the graph");
    assert_eq!(tier.of(1), Some(vec![1.0, 0.0, 0.0, 0.0]));
    assert_eq!(write(4), 2, "caught up with");
    worker.shutdown();
}

/// The graph is believed again only once every event staged when a repair was
/// noticed is folded, and not after the first round of them; another repair
/// starts it over.
#[test]
fn a_repair_is_caught_up_with_only_past_the_events_staged_by_its_end() {
    let mut trust = TierTrust::default();
    assert_eq!(trust.look(0, || unreachable!()), TierState::MatchesGraph);
    assert_eq!(trust.look(1, || 9), TierState::RepairedSince);
    trust.covered(8);
    assert_eq!(trust.look(1, || unreachable!()), TierState::RepairedSince);
    trust.covered(9);
    assert_eq!(trust.look(1, || unreachable!()), TierState::MatchesGraph);

    assert_eq!(trust.look(2, || 12), TierState::RepairedSince);
    assert_eq!(trust.look(3, || 20), TierState::RepairedSince);
    trust.covered(12);
    assert_eq!(trust.look(3, || unreachable!()), TierState::RepairedSince);
    trust.covered(25);
    assert_eq!(trust.look(3, || unreachable!()), TierState::MatchesGraph);
}

/// Repair the whole tree of exact vectors. The catalog here names no index,
/// so it ends empty: whatever is in it later was stored after.
fn empty_by_a_repair(fx: &Fixture) {
    use coordinode_storage::engine::rebuild::Rebuild;
    let repaired =
        coordinode_query::index::vector_repair::repair_vectors(&fx.engine, SHARD, None, true)
            .unwrap();
    assert!(matches!(repaired, Rebuild::Rebuilt { .. }), "{repaired:?}");
}

/// The tree of exact vectors is repaired while the pass preparing a change
/// goes from reading a node to storing its vector, and the node has changed
/// since the read. The pass stores nothing it read before the repair: the
/// change of the node is still unfolded, and a worker stopped there would
/// leave the older vector for good. The pass is taken again, and ends with the
/// newest one stored. Bug prevented: it went over what the repair took.
#[test]
fn a_change_prepared_during_a_repair_stores_nothing_read_before_it() {
    let (fx, oracle, tier) = fixture_over_a_tier();
    let (task, (before, after)) = declare_task(&fx);
    fx.registry.record_built("Item", "embedding", before);
    // The vector of a node is its id in the first coordinate.
    let of = |x: f32| Some(vec![x, 0.0, 0.0, 0.0]);
    let stored = || tier.of(3);
    fx.apply_at(oracle.next().as_raw(), vec![put_task(&fx, task, 3)]);

    let (says, read) = std::sync::mpsc::channel();
    let (go_on, may_store) = std::sync::mpsc::channel::<()>();
    *BEFORE_GAINED_STORED.lock() = Some(Box::new(move || {
        says.send(()).expect("the test waits for it");
        assert!(may_store.recv().is_err());
    }));
    propose_task_as_item(&fx);
    let (worker, nudge, _coverage) = spawn_watched(&fx, 1024);
    nudge.nudge();
    read.recv_timeout(Duration::from_secs(60))
        .expect("the pass read the node");

    let mut changed = NodeRecord::new(task);
    let newest = Value::Vector(vec![30.0, 0.0, 0.0, 0.0]);
    changed.props.insert(fx.field, newest);
    fx.apply_at(
        oracle.next().as_raw(),
        vec![Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(3)),
            value: changed.to_msgpack().unwrap(),
        }],
    );
    empty_by_a_repair(&fx);
    assert_eq!(stored(), None);

    // The change of the node is folded only after what the pass did is seen.
    let round = HeldRound::next();
    drop(go_on);
    round.reached("the round with the change of the node");
    let after_the_pass = stored();
    drop(round);
    eventually("the newest vector is stored", || stored() == of(30.0));
    eventually("the change is followed", || {
        fx.registry
            .held("Item", "embedding")
            .is_some_and(|held| held.candidate == Some((after.clone(), true)))
    });
    worker.shutdown();
    assert_ne!(after_the_pass, of(3.0), "read before the repair");
    assert_eq!(stored(), of(30.0));
}

/// An index that cannot take a stored vector stays offline: its readers are
/// no reason to read the whole store again and be refused again.
#[test]
fn a_reader_does_not_repeat_a_rebuild_the_index_refused() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    let fx = fixture();
    let in_force = coordinode_query::index::membership::label_carriers(&fx.engine, "Item").unwrap();
    let mut record = NodeRecord::new(fx.item);
    // Of another dimension than the index declares.
    record.props.insert(fx.field, Value::Vector(vec![1.0, 0.0]));
    fx.apply_at(
        1,
        vec![Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(SHARD, NodeId::from_raw(1)),
            value: record.to_msgpack().unwrap(),
        }],
    );
    fx.registry.record_built("Item", "embedding", None);
    let looks = Arc::new(AtomicUsize::new(0));
    *LOOK_FAILS.lock() = Some(Box::new({
        let looks = Arc::clone(&looks);
        move || {
            looks.fetch_add(1, SeqCst);
            false
        }
    }));
    let (worker, _nudge, _coverage) = spawn_watched(&fx, 1024);
    let offline = || {
        fx.registry
            .health_snapshot("Item", "embedding")
            .is_some_and(|health| health.is_offline())
    };
    eventually("the rebuild is refused", offline);
    std::thread::sleep(QUIET);
    let before = looks.load(SeqCst);
    for _ in 0..5 {
        search_as(&fx, &in_force);
    }
    std::thread::sleep(QUIET);
    let after = looks.load(SeqCst);
    worker.shutdown();
    assert_eq!(after, before, "a reader sent the worker to the store again");
    assert!(offline(), "the index stays offline");
}
