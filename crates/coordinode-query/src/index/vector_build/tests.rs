use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_vector::health::HealthSignal;

use coordinode_modality::{LocalNodeStore, NodeStore as _};
use coordinode_storage::engine::tap::Tapped;

use super::{BuildOutcome, BuildTarget, ScanStart, VectorBuild};
use crate::index::membership::LabelCarriers;
use crate::index::{VectorIndexConfig, VectorIndexRegistry};
use coordinode_core::schema::label_id::LabelId;

struct Fixture {
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
    registry: VectorIndexRegistry,
    field: u32,
    fields: FieldInterner,
    _dir: tempfile::TempDir,
}

/// An oracle-backed engine, where commit timestamps are seqnos as in every
/// deployment, with a 3-dimensional `Doc.embedding` index registered and
/// marked rebuilding, as a build starts it.
fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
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
        .expect("open engine"),
    );
    let registry = VectorIndexRegistry::new();
    registry.register(
        crate::index::IndexDescriptor::hnsw(
            "emb",
            "Doc",
            "embedding",
            VectorIndexConfig {
                dimensions: 3,
                metric: coordinode_core::graph::types::VectorMetric::Cosine,
                m: 16,
                ef_construction: 200,
                quantization: coordinode_vector::hnsw::QuantizationCodec::None,
                offload_vectors: false,
                ef_search: None,
                rerank_candidates: None,
            },
        )
        .bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );
    registry
        .health_handle("Doc", "embedding")
        .expect("health")
        .report_rebuild_progress(0.0, 0);
    let mut fields = FieldInterner::new();
    let field = fields.intern("embedding");
    Fixture {
        engine,
        oracle,
        registry,
        field,
        fields,
        _dir: dir,
    }
}

impl Fixture {
    /// The catalog identity of `name`, bound on first use as a write binds it.
    fn label(&self, name: &str) -> LabelId {
        coordinode_modality::LocalSchemaStore::new(&self.engine)
            .bind_label(name)
            .expect("bind label")
    }

    /// The carriers of `name`, which no type implies here.
    fn carriers(&self, name: &str) -> LabelCarriers {
        LabelCarriers::stored_only(self.label(name))
    }

    /// Apply a `Doc` node with `vector` at `commit_ts`, as a Raft apply or a
    /// commit that reserved its timestamp early would.
    fn apply_doc_at(&self, id: u64, vector: [f32; 3], commit_ts: u64) {
        let doc = record(self.label("Doc"), self.field, vector);
        self.apply_at(put(0, id, &doc), commit_ts);
    }

    /// Apply `record` as node `id` of `shard`, at a fresh commit timestamp.
    fn apply_record(&self, shard: u16, id: u64, record: &NodeRecord) {
        self.apply_at(put(shard, id, record), self.oracle.next().as_raw());
    }

    /// Delete node `id` of shard 0.
    fn delete_node(&self, id: u64) {
        self.apply_at(
            Mutation::Delete {
                partition: PartitionId::Node,
                key: coordinode_core::graph::node::encode_node_key(0, NodeId::from_raw(id)),
            },
            self.oracle.next().as_raw(),
        );
    }

    fn apply_at(&self, mutation: Mutation, commit_ts: u64) {
        self.engine
            .apply_proposal_at(
                &coordinode_storage::engine::scope::store_unit([mutation]),
                commit_ts,
            )
            .expect("apply");
    }

    fn health(&self) -> Arc<HealthSignal> {
        self.registry
            .health_handle("Doc", "embedding")
            .expect("health")
    }

    /// A transaction left open, the way a statement still running is.
    fn open_transaction(&self) -> Transaction<'_> {
        Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next())
    }

    /// Run a build on its own thread, `during` it on this one, and return
    /// how the build ended.
    fn build_while(&self, during: impl FnOnce(&HealthSignal)) -> Result<BuildOutcome, String> {
        let hnsw = self.registry.get("Doc", "embedding").expect("hnsw");
        let health = self.health();
        let token = self.registry.new_build_token();
        std::thread::scope(|scope| {
            let build = scope.spawn(|| self.build(&hnsw, &health, &token));
            during(&health);
            build.join().expect("build thread")
        })
    }

    fn build(
        &self,
        hnsw: &std::sync::RwLock<coordinode_vector::hnsw::HnswIndex>,
        health: &HealthSignal,
        token: &crate::index::BuildToken,
    ) -> Result<BuildOutcome, String> {
        let doc = self.carriers("Doc");
        VectorBuild {
            engine: &self.engine,
            token,
            shard_id: 0,
            targets: &[BuildTarget {
                hnsw,
                health,
                label: "Doc",
                carriers: Some(&doc),
                field_id: self.field,
                tier: None,
            }],
        }
        .run()
    }

    /// What the indexes' maintainer (the worker following the applied
    /// commits) does with an applied write of node `id` on shard 0: reconcile
    /// every index with the record as it stands. The registry leaves it to a
    /// build that owns the index, as it does for the worker.
    fn maintain(&self, fields: &FieldInterner, id: u64) {
        use coordinode_modality::{LocalNodeStore, NodeStore as _};
        let read = Transaction::new(
            &self.engine,
            None,
            coordinode_core::txn::timestamp::Timestamp::ZERO,
            None,
        );
        let record = LocalNodeStore
            .get_many(&read, 0, &[NodeId::from_raw(id)])
            .expect("read")
            .pop()
            .flatten();
        for def in self.registry.all_definitions() {
            let property = def.property();
            let label = self.label(&def.label);
            let vector = record
                .as_ref()
                .filter(|r| r.primary_label() == Some(label))
                .and_then(|r| r.props.get(&fields.lookup(property)?))
                .and_then(coordinode_core::graph::types::try_extract_vector);
            match vector {
                Some(vector) => self
                    .registry
                    .on_vectors_written(&def.label, property, vec![(NodeId::from_raw(id), vector)])
                    .expect("an admitted vector"),
                None => self
                    .registry
                    .on_vector_removed(&def.label, property, NodeId::from_raw(id)),
            }
        }
    }

    /// Run a build of `targets` with its scan held at its first insert into
    /// `held` (which needs a member to insert), run `during` while it waits,
    /// with the tap open and the index still the build's, then let it go.
    fn build_with_scan_held(
        &self,
        held: &std::sync::RwLock<coordinode_vector::hnsw::HnswIndex>,
        targets: &[BuildTarget<'_>],
        during: impl FnOnce(),
    ) -> Result<BuildOutcome, String> {
        let token = self.registry.new_build_token();
        let (taken, snapshot) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            let lock = held.write().expect("graph");
            let build = scope.spawn(|| {
                let signal = SnapshotTaken {
                    taken,
                    release: None,
                };
                tracing::subscriber::with_default(signal, || {
                    VectorBuild {
                        engine: &self.engine,
                        token: &token,
                        shard_id: 0,
                        targets,
                    }
                    .run()
                })
            });
            // The build has opened its tap and taken its snapshot; its scan's
            // first insert waits for this lock.
            snapshot
                .recv_timeout(Duration::from_secs(30))
                .expect("the build took its snapshot");
            during();
            drop(lock);
            build.join().expect("build thread")
        })
    }

    /// Run a build of the `Doc.embedding` index held between its snapshot
    /// and the start of its scan, run `during` there, then let it go.
    fn build_doc_with_snapshot_held(&self, during: impl FnOnce()) -> Result<BuildOutcome, String> {
        self.build_doc_storing_with_snapshot_held(None, during)
    }

    /// The same, over the truth tier `tier`.
    fn build_doc_storing_with_snapshot_held(
        &self,
        tier: Option<&coordinode_vector::storage::VectorTierHandle>,
        during: impl FnOnce(),
    ) -> Result<BuildOutcome, String> {
        let hnsw = self.registry.get("Doc", "embedding").expect("hnsw");
        let health = self.health();
        let doc = self.carriers("Doc");
        let token = self.registry.new_build_token();
        let (taken, snapshot) = std::sync::mpsc::sync_channel(1);
        let (go, release) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let build = scope.spawn(|| {
                let signal = SnapshotTaken {
                    taken,
                    release: Some(std::sync::Mutex::new(release)),
                };
                tracing::subscriber::with_default(signal, || {
                    VectorBuild {
                        engine: &self.engine,
                        token: &token,
                        shard_id: 0,
                        targets: &[BuildTarget {
                            hnsw: &hnsw,
                            health: &health,
                            label: "Doc",
                            carriers: Some(&doc),
                            field_id: self.field,
                            tier,
                        }],
                    }
                    .run()
                })
            });
            snapshot
                .recv_timeout(Duration::from_secs(30))
                .expect("the build took its snapshot");
            during();
            go.send(()).expect("the build waits");
            build.join().expect("build thread")
        })
    }

    /// `build_with_scan_held` over the `Doc.embedding` index alone.
    fn build_doc_with_scan_held(&self, during: impl FnOnce()) -> Result<BuildOutcome, String> {
        let hnsw = self.registry.get("Doc", "embedding").expect("hnsw");
        let health = self.health();
        let doc = self.carriers("Doc");
        self.build_with_scan_held(
            &hnsw,
            &[BuildTarget {
                hnsw: &hnsw,
                health: &health,
                label: "Doc",
                carriers: Some(&doc),
                field_id: self.field,
                tier: None,
            }],
            during,
        )
    }

    fn indexed(&self, query: [f32; 3], id: u64) -> bool {
        let hnsw = self.registry.get("Doc", "embedding").expect("hnsw");
        let graph = hnsw.read().expect("hnsw");
        graph
            .search(&query, 1)
            .expect("an evaluable query")
            .iter()
            .any(|r| r.id == id)
    }

    fn graph_len(&self) -> usize {
        let hnsw = self.registry.get("Doc", "embedding").expect("hnsw");
        let graph = hnsw.read().expect("hnsw");
        graph.len()
    }
}

/// Tells the test, on the build's thread, when the build has opened its tap
/// and taken its snapshot: the build reports that moment as an event. With
/// `release`, the build then waits there until the test lets it scan.
struct SnapshotTaken {
    taken: std::sync::mpsc::SyncSender<()>,
    release: Option<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>,
}

impl tracing::Subscriber for SnapshotTaken {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Opened(bool);
        impl tracing::field::Visit for Opened {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" && format!("{value:?}") == "vector build: tap open" {
                    self.0 = true;
                }
            }
        }
        let mut opened = Opened(false);
        event.record(&mut opened);
        if !opened.0 {
            return;
        }
        // A full channel was told already; a closed one has a test no
        // longer waiting, and neither needs telling again.
        if self.taken.try_send(()).is_ok()
            && let Some(release) = &self.release
        {
            release
                .lock()
                .expect("release")
                .recv()
                .expect("the test lets the build scan");
        }
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

/// A node of `label` carrying `vector` in `field`.
fn record(label: LabelId, field: u32, vector: [f32; 3]) -> NodeRecord {
    let mut record = NodeRecord::new(label);
    record.set(field, Value::Vector(vector.to_vec()));
    record
}

fn put(shard: u16, id: u64, record: &NodeRecord) -> Mutation {
    Mutation::Put {
        partition: PartitionId::Node,
        key: coordinode_core::graph::node::encode_node_key(shard, NodeId::from_raw(id)),
        value: record.to_msgpack().expect("encode"),
    }
}

/// A write that lands while the index is being built reaches it, whatever
/// its commit timestamp. The one here was timestamped before the build
/// started and applies during the scan: below every snapshot the build took,
/// so no timestamp selects it, and its maintainer leaves it to the build,
/// whose tap holds it.
#[test]
fn a_write_landing_below_every_build_snapshot_reaches_the_index() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let early = fx.oracle.next().as_raw();
    // A commit after `early` lands before the build, so every snapshot the
    // build takes is above `early` whatever the clock's resolution: the late
    // write is below all of them.
    fx.apply_doc_at(2, [0.0, 0.5, 0.5], fx.oracle.next().as_raw());

    let outcome = fx.build_doc_with_scan_held(|| {
        fx.apply_doc_at(7, [1.0, 0.0, 0.0], early);
        fx.maintain(&fx.fields, 7);
    });

    // A write below the snapshot that lands during the scan is in the scan
    // if the scan reaches its key afterwards, and in the tap either way;
    // the fold reconciles it, so both counts are a complete build.
    assert!(
        matches!(outcome, Ok(BuildOutcome::Complete { scanned: 2 | 3 })),
        "{outcome:?}"
    );
    assert_eq!(
        fx.graph_len(),
        3,
        "the nodes written before the build and the late one, once each"
    );
    assert!(fx.indexed([1.0, 0.0, 0.0], 7), "the late write is indexed");
}

/// The scan has stored a node's vector as its snapshot has it when the node
/// changes: the build ends with the vector of the change in the truth tier,
/// as in the graph. The change is folded after the scan, so the last vector
/// stored is the newest.
#[test]
fn a_build_leaves_the_newest_vector_in_the_truth_tier() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let registry = VectorIndexRegistry::with_vector_tier(Arc::clone(&fx.engine));
    let tier = registry.tier_handle(3, fx.field).expect("a tier");
    let stored = || tier.multi_get_f32(&[1]).expect("read the tier").remove(0);
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let (health, doc) = (fx.health(), fx.carriers("Doc"));

    let outcome = fx.build_with_scan_held(
        &hnsw,
        &[BuildTarget {
            hnsw: &hnsw,
            health: &health,
            label: "Doc",
            carriers: Some(&doc),
            field_id: fx.field,
            tier: Some(&tier),
        }],
        || {
            // The scan stores its group and then waits for the graph.
            let until = Instant::now() + Duration::from_secs(30);
            while stored().is_none() {
                assert!(Instant::now() < until, "the scan stored nothing");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(stored(), Some(vec![0.0, 1.0, 0.0]), "of the snapshot");
            fx.apply_doc_at(1, [1.0, 0.0, 0.0], fx.oracle.next().as_raw());
        },
    );

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert_eq!(stored(), Some(vec![1.0, 0.0, 0.0]), "of the change");
    assert!(fx.indexed([1.0, 0.0, 0.0], 1));
}

/// A build whose index was replaced goes on unstopped for a while, reading
/// what its old snapshot has: it stores none of it over what the new index
/// stored under the same keys.
#[test]
fn a_build_of_a_replaced_index_stores_nothing() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let registry = VectorIndexRegistry::with_vector_tier(Arc::clone(&fx.engine));
    let old = registry.tier_handle(3, fx.field).expect("a tier");
    let new = registry.tier_handle(3, fx.field).expect("a tier");
    old.let_go();
    assert!(new.store([(1, &[1.0, 0.0, 0.0][..])]).expect("store"));

    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let (health, doc) = (fx.health(), fx.carriers("Doc"));
    let token = fx.registry.new_build_token();
    VectorBuild {
        engine: &fx.engine,
        token: &token,
        shard_id: 0,
        targets: &[BuildTarget {
            hnsw: &hnsw,
            health: &health,
            label: "Doc",
            carriers: Some(&doc),
            field_id: fx.field,
            tier: Some(&old),
        }],
    }
    .run()
    .expect("build");
    let stored = new.multi_get_f32(&[1]).expect("read the tier");
    assert_eq!(stored, [Some(vec![1.0, 0.0, 0.0])]);
}

/// The truth tier is repaired after the build took its snapshot, from a node
/// changed since: the vector of the snapshot is never stored over the one the
/// repair took, not even until the build folds the change, for a build
/// stopped before that leaves it there. Bug prevented: the scan stored what
/// its old snapshot had.
#[test]
fn a_scan_stores_nothing_older_than_a_repair_of_the_truth_tier() {
    use coordinode_vector::storage::{VectorTierError, VectorTierHandle, VectorTierStorage};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Everything stored, in order.
    #[derive(Default)]
    struct Journaling {
        stored: Mutex<Vec<(u64, Vec<f32>)>>,
        rewrites: AtomicU64,
    }
    impl VectorTierStorage for Journaling {
        fn put_f32(&self, _: u32, _: u32, id: u64, v: &[f32]) -> Result<(), VectorTierError> {
            self.stored.lock().expect("stored").push((id, v.to_vec()));
            Ok(())
        }

        fn multi_get_f32(
            &self,
            _: u32,
            _: u32,
            ids: &[u64],
        ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError> {
            Ok(vec![None; ids.len()])
        }

        fn rewrites(&self) -> u64 {
            self.rewrites.load(Ordering::SeqCst)
        }
    }

    let fx = fixture();
    let (old, new) = ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
    fx.apply_doc_at(1, old, fx.oracle.next().as_raw());
    fx.apply_doc_at(2, old, fx.oracle.next().as_raw());
    let backend = Arc::new(Journaling::default());
    let tier = VectorTierHandle::new(backend.clone(), 3, fx.field);

    let outcome = fx.build_doc_storing_with_snapshot_held(Some(&tier), || {
        fx.apply_doc_at(1, new, fx.oracle.next().as_raw());
        // The scan started afresh does not meet it any more.
        fx.delete_node(2);
        backend.rewrites.fetch_add(1, Ordering::SeqCst);
    });

    let stored = backend.stored.lock().expect("stored").clone();
    assert!(!stored.is_empty(), "the build stores what it reads");
    assert!(
        stored.iter().all(|put| *put == (1, new.to_vec())),
        "{stored:?}"
    );
    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert!(fx.indexed(new, 1));
    assert_eq!(fx.graph_len(), 1);
}

/// A vector the truth tier did not take fails the build with the tier's
/// error, and is not in the graph: a graph holds nothing the tier lacks.
#[test]
fn a_build_fails_on_a_vector_the_truth_tier_refuses() {
    use coordinode_vector::storage::{VectorTierError, VectorTierHandle, VectorTierStorage};

    struct Refusing;
    impl VectorTierStorage for Refusing {
        fn put_f32(&self, _: u32, _: u32, _: u64, _: &[f32]) -> Result<(), VectorTierError> {
            Err("the device is full".into())
        }

        fn multi_get_f32(
            &self,
            _: u32,
            _: u32,
            ids: &[u64],
        ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError> {
            Ok(vec![None; ids.len()])
        }

        fn rewrites(&self) -> u64 {
            0
        }
    }

    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let tier = VectorTierHandle::new(Arc::new(Refusing), 3, fx.field);
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let (health, doc) = (fx.health(), fx.carriers("Doc"));
    let token = fx.registry.new_build_token();
    let outcome = VectorBuild {
        engine: &fx.engine,
        token: &token,
        shard_id: 0,
        targets: &[BuildTarget {
            hnsw: &hnsw,
            health: &health,
            label: "Doc",
            carriers: Some(&doc),
            field_id: fx.field,
            tier: Some(&tier),
        }],
    }
    .run();
    let reason = outcome.expect_err("the vector was not stored");
    assert!(reason.contains("the device is full"), "{reason}");
    assert_eq!(fx.graph_len(), 0);
}

/// A partition cleared during the build cannot be listed key by key: the
/// build starts over from a fresh snapshot and indexes what the partition
/// holds afterwards.
// Clearing a partition wholesale is a storage operation no store exposes.
#[allow(clippy::disallowed_types)]
#[test]
fn a_build_whose_partition_is_replaced_scans_again() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());

    let outcome = fx.build_doc_with_scan_held(|| {
        fx.engine
            .clear_partition(coordinode_storage::engine::partition::Partition::Node)
            .expect("clear");
        fx.apply_doc_at(9, [0.0, 0.0, 1.0], fx.oracle.next().as_raw());
    });
    // The write landed while the build owned the index (the tap or a scan
    // took it) or after it handed the index over, which a build that
    // rescanned the empty partition can do first: then its maintainer takes
    // it, here once the graph is no longer held.
    fx.maintain(&fx.fields, 9);

    assert!(
        matches!(outcome, Ok(BuildOutcome::Complete { .. })),
        "{outcome:?}"
    );
    assert!(
        fx.indexed([0.0, 0.0, 1.0], 9),
        "the node written after the clear is indexed"
    );
}

/// A partition cleared after the build took its snapshot and before its
/// scan began moves the retention horizon past that snapshot: the build
/// starts over from a fresh one, as for a clear during the scan, rather than
/// failing on history the clear released.
// Clearing a partition wholesale is a storage operation no store exposes.
#[allow(clippy::disallowed_types)]
#[test]
fn a_partition_replaced_before_the_scan_begins_scans_afresh() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());

    let outcome = fx.build_doc_with_snapshot_held(|| {
        fx.engine
            .clear_partition(coordinode_storage::engine::partition::Partition::Node)
            .expect("clear");
        fx.apply_doc_at(9, [0.0, 0.0, 1.0], fx.oracle.next().as_raw());
    });

    assert!(
        matches!(outcome, Ok(BuildOutcome::Complete { .. })),
        "{outcome:?}"
    );
    assert!(
        fx.indexed([0.0, 0.0, 1.0], 9),
        "the node written after the clear is indexed"
    );
    assert_eq!(fx.graph_len(), 1, "the cleared node is gone");
}

/// A scan refused because the history under its snapshot was released starts
/// over from a fresh snapshot even when the tap does not say the partition
/// was replaced: the tap is marked only after the history goes, so a scan
/// can fail before the mark is there.
// Clearing a partition wholesale is a storage operation no store exposes.
#[allow(clippy::disallowed_types)]
#[test]
fn a_scan_refused_for_released_history_starts_over_without_the_tap() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let (tap, snapshot) = LocalNodeStore.tap_writes(&fx.engine).expect("tap");
    let start = ScanStart {
        snapshot,
        rewrites: 0,
    };
    fx.engine
        .clear_partition(coordinode_storage::engine::partition::Partition::Node)
        .expect("clear");
    fx.apply_doc_at(9, [0.0, 0.0, 1.0], fx.oracle.next().as_raw());
    // As if the scan failed before the clear marked the tap.
    assert_eq!(tap.take(), Tapped::Replaced);

    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let doc = fx.carriers("Doc");
    let token = fx.registry.new_build_token();
    let outcome = VectorBuild {
        engine: &fx.engine,
        token: &token,
        shard_id: 0,
        targets: &[BuildTarget {
            hnsw: &hnsw,
            health: &health,
            label: "Doc",
            carriers: Some(&doc),
            field_id: fx.field,
            tier: None,
        }],
    }
    .scan_from(&tap, start, None);

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert!(fx.indexed([0.0, 0.0, 1.0], 9), "the node after the clear");
    assert_eq!(fx.graph_len(), 1, "the cleared node is gone");
}

/// A scan started over reports progress again, which keeps the index
/// rebuilding; the build hands it over once that scan is in, so the index
/// ends ready rather than rebuilding forever. The label is large enough for
/// the scan to report progress, and the range removed is empty, so every
/// node stays and is scanned again.
// Removing a key range is a storage operation no store exposes.
#[allow(clippy::disallowed_types)]
#[test]
fn a_build_that_scans_again_ends_ready() {
    let fx = fixture();
    let doc = fx.label("Doc");
    let nodes = coordinode_storage::engine::scope::store_unit(
        (1..=1_500u64).map(|id| put(0, id, &record(doc, fx.field, [id as f32, 1.0, 0.0]))),
    );
    fx.engine
        .apply_proposal_at(&nodes, fx.oracle.next().as_raw())
        .expect("apply");

    let outcome = fx.build_doc_with_scan_held(|| {
        let empty =
            |shard| coordinode_core::graph::node::encode_node_key(shard, NodeId::from_raw(0));
        fx.engine
            .remove_range(
                coordinode_storage::engine::partition::Partition::Node,
                &empty(1),
                &empty(2),
            )
            .expect("remove range");
    });

    assert!(matches!(outcome, Ok(BuildOutcome::Complete { .. })));
    let state = fx.health().snapshot();
    assert!(state.is_ready(), "the index ends ready, got {state:?}");
    assert_eq!(fx.graph_len(), 1_500, "every node is in the graph once");
}

/// A build ends on its own, marks the index ready, and publishes a freshness
/// watermark covering the store as it stood. A transaction left open does
/// not hold it: whatever that transaction commits, the maintainer inserts.
#[test]
fn a_build_ends_ready_and_fresh() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let before = fx.engine.snapshot();
    let _open = fx.open_transaction();

    let outcome = fx.build_while(|_| {});

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    let health = fx.health().snapshot();
    assert!(health.is_ready());
    assert!(
        fx.health().indexed_hlc() >= before,
        "the watermark covers every write made before the build"
    );
}

/// A label bound while an index of it is being built has members the build
/// takes for no one's: it began when no node could carry the label. The build
/// ends without claiming the first of them, which its graph does not hold.
#[test]
fn a_build_begun_before_its_label_was_bound_claims_no_member_of_it() {
    let fx = fixture();
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    let (says, scanned) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *super::BEFORE_HAND_OVER.lock() = Some(Box::new(move |_| {
        says.send(()).expect("the test waits for it");
        assert!(released.recv().is_err());
    }));
    let (outcome, commit) = std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            VectorBuild {
                engine: &fx.engine,
                token: &token,
                shard_id: 0,
                targets: &[BuildTarget {
                    hnsw: &hnsw,
                    health: &health,
                    label: "Doc",
                    carriers: None,
                    field_id: fx.field,
                    tier: None,
                }],
            }
            .run()
        });
        assert_eq!(scanned.recv_timeout(Duration::from_secs(30)), Ok(()));
        let doc = record(fx.label("Doc"), fx.field, [1.0, 0.0, 0.0]);
        let commit = fx.oracle.next().as_raw();
        fx.apply_at(put(0, 1, &doc), commit);
        drop(release);
        (build.join().expect("build thread"), commit)
    });

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 0 }));
    assert!(!hnsw.read().expect("graph").contains(1));
    assert!(
        health.indexed_hlc() < commit,
        "the watermark {} covers the commit at {commit}, which the graph does not hold",
        health.indexed_hlc()
    );
}

/// A build finishes while writes never stop. Waiting for the write tap to
/// run dry before handing over, or before closing, would wait forever when
/// the partition is written without pause, and the index would stay
/// rebuilding for as long as the load lasted. The writer here maintains the
/// index the way the write path does: it inserts its own vector, which the
/// registry leaves to the build while the index is rebuilding.
#[test]
fn a_build_finishes_under_writes_that_never_pause() {
    let fx = fixture();
    // Directions spread over the sphere: under cosine, vectors along one
    // growing coordinate are near-duplicates, and every insert degenerates.
    let spread = |id: u64| {
        [
            (id % 97) as f32 + 1.0,
            (id % 89) as f32 - 44.0,
            (id % 83) as f32 - 41.0,
        ]
    };
    for id in 1..=2000u64 {
        fx.apply_doc_at(id, spread(id), fx.oracle.next().as_raw());
    }
    let done = std::sync::atomic::AtomicBool::new(false);
    // Only a guard against a test that never ends: the property is that the
    // build finishes while the writer is still writing, which a build waiting
    // for a quiet tap never does, however long the writer is given.
    let deadline = Instant::now() + Duration::from_secs(120);

    let (outcome, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut id = 1_000_000u64;
            while !done.load(std::sync::atomic::Ordering::Relaxed) && Instant::now() < deadline {
                let vector = spread(id);
                fx.apply_doc_at(id, vector, fx.oracle.next().as_raw());
                fx.registry
                    .on_vector_written("Doc", NodeId::from_raw(id), "embedding", &vector)
                    .expect("an admitted vector");
                id += 1;
            }
            id - 1_000_000
        });
        let outcome = fx.build_while(|_| {});
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        (outcome, writer.join().expect("writer"))
    });

    assert!(
        Instant::now() < deadline,
        "the build ran until the writer gave up: it never finished under load"
    );
    assert!(matches!(outcome, Ok(BuildOutcome::Complete { .. })));
    assert!(written > 0, "the writer never ran beside the build");
    assert!(fx.health().snapshot().is_ready());
}

/// A write that lands while the scan runs is in the graph before the index
/// is marked ready. The writers leave it to the build while the index
/// rebuilds and the feed releases it, so a search of a ready index finds it
/// only in the graph. The test holds a read of the graph, which keeps the
/// build's fold out, and watches whether the index turns ready meanwhile
/// without the node.
#[test]
fn a_write_during_the_scan_is_in_the_graph_before_the_index_is_ready() {
    // Past the first progress report (a thousand nodes), so the write lands
    // mid-scan.
    write_during_the_scan_is_in_the_graph_before_ready(1500);
}

/// The same over a scan long enough for many progress reports.
#[test]
fn a_write_during_a_long_scan_is_in_the_graph_before_the_index_is_ready() {
    write_during_the_scan_is_in_the_graph_before_ready(5000);
}

fn write_during_the_scan_is_in_the_graph_before_ready(n: u64) {
    let fx = fixture();
    let v = |id: u64| [1.0, id as f32, (id % 7) as f32];
    for id in 1..=n {
        fx.apply_doc_at(id, v(id), fx.oracle.next().as_raw());
    }
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");

    let ready_without_it = std::sync::atomic::AtomicBool::new(false);
    let outcome = fx.build_while(|health| {
        // Mid-scan: the first progress report comes after a thousand nodes.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !matches!(
            health.snapshot(),
            coordinode_vector::health::IndexHealthState::Rebuilding { progress, .. } if progress > 0.0
        ) {
            assert!(Instant::now() < deadline, "the scan never reported progress");
            std::thread::sleep(Duration::from_micros(200));
        }
        fx.apply_doc_at(9_999, [0.0, 0.0, 1.0], fx.oracle.next().as_raw());
        // Held until the index turns ready, or long enough to know that it
        // waits for the fold this read keeps out.
        let graph = hnsw.read().expect("graph");
        let watch = Instant::now() + Duration::from_secs(120);
        let mut held_ready = false;
        while Instant::now() < watch {
            if !health.snapshot().is_rebuilding() {
                ready_without_it.store(
                    !graph.contains(9_999),
                    std::sync::atomic::Ordering::Relaxed,
                );
                break;
            }
            if !held_ready && graph.len() >= n as usize {
                // The scan is in; a correct build now waits on this read.
                held_ready = true;
                let settle = Instant::now() + Duration::from_secs(2);
                while Instant::now() < settle && health.snapshot().is_rebuilding() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                if health.snapshot().is_rebuilding() {
                    break;
                }
                continue;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });

    assert!(matches!(outcome, Ok(BuildOutcome::Complete { .. })));
    assert!(
        !ready_without_it.load(std::sync::atomic::Ordering::Relaxed),
        "the index was ready while a write of the scan was not in the graph"
    );
    let graph = hnsw.read().expect("graph");
    assert!(
        graph.contains(9_999),
        "the write of the scan never reached the graph"
    );
}

/// Writes landing during the scan are folded in more than one chunk (one
/// past a whole chunk), and the writes after the handover are their
/// maintainer's: every one of them is a member when the build ends, beside
/// every scanned node.
#[test]
fn every_node_written_across_the_build_is_a_member() {
    nodes_written_across_the_build_are_members(8, super::TAP_FOLD_CHUNK as u64 + 1, 8);
}

/// The same with thousands of nodes scanned and written.
#[test]
fn every_node_written_across_a_large_build_is_a_member() {
    nodes_written_across_the_build_are_members(3000, 1500, 500);
}

/// `scanned` nodes before the build, `during` written while its scan is held
/// and `after` once it ends.
fn nodes_written_across_the_build_are_members(scanned: u64, during: u64, after: u64) {
    let fx = fixture();
    let v = |id: u64| [1.0, id as f32, (id % 7) as f32];
    for id in 1..=scanned {
        fx.apply_doc_at(id, v(id), fx.oracle.next().as_raw());
    }

    let held = scanned + during;
    let outcome = fx.build_doc_with_scan_held(|| {
        for id in scanned + 1..=held {
            fx.apply_doc_at(id, v(id), fx.oracle.next().as_raw());
            fx.maintain(&fx.fields, id);
        }
    });
    let total = held + after;
    for id in held + 1..=total {
        fx.apply_doc_at(id, v(id), fx.oracle.next().as_raw());
        fx.maintain(&fx.fields, id);
    }

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned }));
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let graph = hnsw.read().expect("graph");
    let absent: Vec<u64> = (1..=total).filter(|&id| !graph.contains(id)).collect();
    assert!(absent.is_empty(), "not in the graph: {absent:?}");
    assert_eq!(graph.len(), total as usize);
}

/// A node that stops being a member while the build runs (deleted,
/// relabelled, or stripped of its vector) is taken out of the graph, never
/// re-inserted from what the tap delivered; a node that stays a member stays.
#[test]
fn a_node_leaving_the_index_during_the_build_is_removed() {
    let fx = fixture();
    for id in 1..=4 {
        fx.apply_doc_at(id, [0.0, 1.0, id as f32], fx.oracle.next().as_raw());
    }

    let (other, doc) = (fx.label("Other"), fx.label("Doc"));
    let outcome = fx.build_doc_with_scan_held(|| {
        fx.delete_node(1);
        fx.apply_record(0, 2, &record(other, fx.field, [0.0, 1.0, 2.0]));
        fx.apply_record(0, 3, &NodeRecord::new(doc));
        for id in 1..=3 {
            fx.maintain(&fx.fields, id);
        }
    });

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 4 }));
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let graph = hnsw.read().expect("graph");
    for (id, why) in [(1, "deleted"), (2, "relabelled"), (3, "stripped")] {
        assert!(!graph.contains(id), "the {why} node {id} is still indexed");
    }
    assert!(graph.contains(4), "the untouched node left the index");
    assert_eq!(graph.len(), 1);
}

/// A vector rewritten while the build runs ends up in the index at its new
/// value: the fold reads the record as it stands, not as it was scanned.
#[test]
fn a_vector_rewritten_during_the_build_is_indexed_at_its_new_value() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    fx.apply_doc_at(2, [0.0, 0.0, 1.0], fx.oracle.next().as_raw());

    let doc = fx.label("Doc");
    let outcome = fx.build_doc_with_scan_held(|| {
        fx.apply_record(0, 1, &record(doc, fx.field, [1.0, 0.0, 0.0]));
        fx.maintain(&fx.fields, 1);
    });

    assert!(matches!(outcome, Ok(BuildOutcome::Complete { .. })));
    assert!(fx.indexed([1.0, 0.0, 0.0], 1), "found at its new value");
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    assert_eq!(hnsw.read().expect("graph").len(), 2, "still a member, once");
}

/// The build indexes one shard: a node another shard owns, landing while it
/// runs, is delivered by the tap and left out.
#[test]
fn a_write_to_another_shard_is_not_folded() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());

    let doc = fx.label("Doc");
    let outcome = fx.build_doc_with_scan_held(|| {
        fx.apply_record(1, 5, &record(doc, fx.field, [1.0, 0.0, 0.0]));
    });

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert_eq!(fx.graph_len(), 1, "only this shard's node");
}

/// A build cancelled before it reaches the tap stops inside the scan, at the
/// first progress check, instead of reading the whole shard.
#[test]
fn a_cancelled_build_stops_during_the_scan() {
    let fx = fixture();
    for id in 1..=3000u64 {
        fx.apply_doc_at(id, [1.0, id as f32, 0.0], fx.oracle.next().as_raw());
    }
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    token.cancel();

    assert_eq!(
        fx.build(&hnsw, &health, &token),
        Ok(BuildOutcome::Cancelled)
    );
    assert!(
        fx.graph_len() < 3000,
        "the scan went on after the cancellation: {} inserted",
        fx.graph_len()
    );
}

/// Several indexes over one shard share a build: one scan fills each with its
/// own label's vectors, and a write landing during the build reaches the
/// index it belongs to and no other.
#[test]
fn one_build_fills_every_index_of_the_shard() {
    let fx = fixture();
    let mut interner = FieldInterner::new();
    assert_eq!(interner.intern("embedding"), fx.field);
    let pixels = interner.intern("pixels");
    assert!(
        fx.registry
            .register_for_build(
                crate::index::IndexDescriptor::hnsw(
                    "img",
                    "Img",
                    "pixels",
                    VectorIndexConfig {
                        dimensions: 3,
                        metric: coordinode_core::graph::types::VectorMetric::Cosine,
                        m: 16,
                        ef_construction: 200,
                        quantization: coordinode_vector::hnsw::QuantizationCodec::None,
                        offload_vectors: false,
                        ef_search: None,
                        rerank_candidates: None,
                    },
                )
                .bind(
                    crate::index::IndexId::from_raw(2),
                    crate::index::GenerationId::from_raw(2),
                ),
                None,
            )
            .is_some()
    );
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let img = fx.label("Img");
    fx.apply_record(0, 2, &record(img, pixels, [0.0, 0.0, 1.0]));
    let (doc_carriers, img_carriers) = (fx.carriers("Doc"), fx.carriers("Img"));

    let docs = fx.registry.get("Doc", "embedding").expect("docs");
    let imgs = fx.registry.get("Img", "pixels").expect("imgs");
    let doc_health = fx.health();
    let img_health = fx.registry.health_handle("Img", "pixels").expect("health");

    // The scan reaches the Doc node first and waits there.
    let outcome = fx.build_with_scan_held(
        &docs,
        &[
            BuildTarget {
                hnsw: &docs,
                health: &doc_health,
                label: "Doc",
                carriers: Some(&doc_carriers),
                field_id: fx.field,
                tier: None,
            },
            BuildTarget {
                hnsw: &imgs,
                health: &img_health,
                label: "Img",
                carriers: Some(&img_carriers),
                field_id: pixels,
                tier: None,
            },
        ],
        || {
            fx.apply_record(0, 3, &record(img, pixels, [1.0, 0.0, 0.0]));
            fx.maintain(&interner, 3);
        },
    );

    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 2 }));
    let docs = docs.read().expect("docs");
    let imgs = imgs.read().expect("imgs");
    assert_eq!(docs.len(), 1, "only the Doc node");
    assert_eq!(imgs.len(), 2, "the scanned Img node and the late one");
    assert!(
        imgs.search(&[1.0, 0.0, 0.0], 1)
            .expect("an evaluable query")
            .iter()
            .any(|r| r.id == 3)
    );
    assert!(img_health.snapshot().is_ready());
}

/// Build the index of a store holding one committed node while the next
/// `failing` reads of the catalog the build claims its freshness by fail; the
/// commit, and the freshness of the index once ready. No event was folded
/// before, as when a database opens.
fn freshness_with_claim_reads_failing(failing: usize) -> (u64, u64) {
    use std::sync::atomic::Ordering::SeqCst;
    let fx = fixture();
    let commit = fx.oracle.next().as_raw();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], commit);
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    super::CLAIM_READS_FAILING.store(failing, SeqCst);
    let outcome = fx.build(&hnsw, &health, &token);
    let unspent = super::CLAIM_READS_FAILING.swap(0, SeqCst);
    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert_eq!(unspent, 0, "every failure met a read");
    assert!(health.is_ready());
    (commit, health.indexed_hlc())
}

/// The build's last read of the catalog fails once, and nothing is written
/// after: no maintainer has an event to claim by, so the build itself claims
/// the cut its fold covers once the catalog reads again. Before, the index
/// was ready with no freshness until the next write.
#[test]
fn one_failed_read_of_the_catalog_does_not_lose_the_freshness_of_a_build() {
    let (commit, fresh) = freshness_with_claim_reads_failing(1);
    assert!(
        fresh >= commit,
        "the freshness {fresh} stays below the commit at {commit}, which the build scanned"
    );
}

/// A catalog that stays unreadable proves nothing: the build claims no
/// freshness, and leaves the cut its fold covers for whoever reads it next.
#[test]
fn a_claim_the_catalog_cannot_confirm_is_left_and_not_made() {
    use std::sync::atomic::Ordering::SeqCst;
    let fx = fixture();
    let commit = fx.oracle.next().as_raw();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], commit);
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    super::CLAIM_READS_FAILING.store(2, SeqCst);
    let outcome = fx.build(&hnsw, &health, &token);
    assert_eq!(super::CLAIM_READS_FAILING.swap(0, SeqCst), 0);
    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert_eq!(health.indexed_hlc(), 0, "nothing confirms the carriers");
    assert!(health.claim_left().is_some_and(|left| left >= commit));
}

/// A build cancelled as it turns its index ready claims nothing for it: the
/// index is its new owner's by then.
#[test]
fn a_cancelled_build_claims_no_freshness() {
    let fx = fixture();
    fx.apply_doc_at(1, [0.0, 1.0, 0.0], fx.oracle.next().as_raw());
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    *super::BEFORE_READY.lock() = Some(Box::new(|token| token.cancel()));
    let outcome = fx.build(&hnsw, &health, &token);
    assert_eq!(outcome, Ok(BuildOutcome::Complete { scanned: 1 }));
    assert_eq!(health.indexed_hlc(), 0);
    assert_eq!(health.claim_left(), None);
}

/// The storage key of node `id` of shard 0.
fn node_key(id: u64) -> Vec<u8> {
    coordinode_core::graph::node::encode_node_key(0, NodeId::from_raw(id))
}

/// A build reads the shard as it goes: cancelled as its scan begins, it ends
/// so without meeting the row further on that cannot be read. Read ahead of
/// its use, the whole shard would be held in memory as well.
// Damaging a stored row is a storage operation no store exposes.
#[allow(clippy::disallowed_types)]
#[test]
fn a_cancelled_build_reads_nothing_further() {
    let fx = fixture();
    fx.apply_doc_at(1, [1.0, 0.0, 0.0], fx.oracle.next().as_raw());
    fx.engine
        .make_unreadable(
            coordinode_storage::engine::partition::Partition::Node,
            &node_key(2),
        )
        .expect("damage");
    *super::BEFORE_SCAN.lock() = Some(Box::new(|token| token.cancel()));

    assert_eq!(fx.build_while(|_| {}), Ok(BuildOutcome::Cancelled));
}

/// A build cancelled part of the way through its scan concludes nothing of
/// the vectors: those not read could be of another dimension.
#[test]
fn a_cancelled_build_concludes_no_survey() {
    let fx = fixture();
    let doc = fx.label("Doc");
    let nodes = coordinode_storage::engine::scope::store_unit(
        (1..=2_500u64).map(|id| put(0, id, &record(doc, fx.field, [id as f32, 1.0, 0.0]))),
    );
    fx.engine
        .apply_proposal_at(&nodes, fx.oracle.next().as_raw())
        .expect("apply");
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let carriers = fx.carriers("Doc");
    let token = fx.registry.new_build_token();
    let told = std::cell::Cell::new(false);
    let met = |_| token.cancel();
    let concluded = |_, _| {
        told.set(true);
        true
    };

    let outcome = VectorBuild {
        engine: &fx.engine,
        token: &token,
        shard_id: 0,
        targets: &[BuildTarget {
            hnsw: &hnsw,
            health: &health,
            label: "Doc",
            carriers: Some(&carriers),
            field_id: fx.field,
            tier: None,
        }],
    }
    .run_surveying(&super::Survey::new(&met, &concluded));

    assert_eq!(outcome, Ok(BuildOutcome::Cancelled));
    assert!(!told.get(), "a survey was concluded by a part of the nodes");
    assert!(fx.graph_len() < 2_500);
}

/// A stored node whose record does not decode fails the build with the node
/// named: left out, the index would turn ready without it and answer as if it
/// held every node.
// A record no store would write is written past the stores.
#[allow(clippy::disallowed_types)]
#[test]
fn a_node_that_does_not_decode_fails_the_build() {
    let fx = fixture();
    fx.apply_doc_at(1, [1.0, 0.0, 0.0], fx.oracle.next().as_raw());
    fx.engine
        .put(
            coordinode_storage::engine::partition::Partition::Node,
            &node_key(2),
            &[0xff, 0x00],
        )
        .expect("damage");

    let reason = fx.build_while(|_| {}).expect_err("the build must fail");

    assert!(reason.contains("node 2"), "{reason}");
    assert!(!fx.health().snapshot().is_ready());
}

/// A stored vector the index cannot take fails the build with the reason,
/// instead of leaving the node out of a build that then reports complete: a
/// zero vector under the cosine metric this fixture's index uses.
#[test]
fn a_stored_vector_the_index_cannot_take_fails_the_build() {
    let fx = fixture();
    let doc = fx.label("Doc");
    fx.apply_record(0, 1, &record(doc, fx.field, [1.0, 0.0, 0.0]));
    fx.apply_record(0, 2, &record(doc, fx.field, [0.0, 0.0, 0.0]));
    let hnsw = fx.registry.get("Doc", "embedding").expect("hnsw");
    let health = fx.health();
    let token = fx.registry.new_build_token();
    let reason = fx
        .build(&hnsw, &health, &token)
        .expect_err("the build must fail");
    assert!(reason.contains("node 2"), "{reason}");
    assert!(reason.contains("zero"), "{reason}");
}

/// A stored vector of another dimension than the index declares fails the
/// build, whether the scan or the last fold meets it, and even as the first
/// vector of the graph: taken, it would fix the graph at its own dimension,
/// which then refuses every vector of the declared one.
#[test]
fn a_stored_vector_of_an_undeclared_dimension_fails_the_build() {
    let narrow = |fx: &Fixture| {
        let mut narrow = NodeRecord::new(fx.label("Doc"));
        narrow.set(fx.field, Value::Vector(vec![1.0, 0.0]));
        narrow
    };
    let refused = |fx: &Fixture, outcome: Result<BuildOutcome, String>| {
        let reason = outcome.expect_err("the build must fail");
        assert!(reason.contains("node 1"), "{reason}");
        assert!(reason.contains("dimensions differ: 2 and 3"), "{reason}");
        assert_eq!(fx.graph_len(), 0, "the graph took the vector");
        assert!(!fx.health().snapshot().is_ready());
    };

    let scanned = fixture();
    scanned.apply_record(0, 1, &narrow(&scanned));
    let outcome = scanned.build_while(|_| {});
    refused(&scanned, outcome);

    let folded = fixture();
    // Landed past the scan's snapshot, so the write tap alone delivers it.
    let outcome = folded.build_doc_with_snapshot_held(|| {
        folded.apply_record(0, 1, &narrow(&folded));
    });
    refused(&folded, outcome);
}
