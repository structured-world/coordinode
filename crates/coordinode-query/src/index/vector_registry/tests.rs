use super::*;
use crate::index::VectorIndexConfig;
use coordinode_cluster::{PartitionSet, VectorShardRouter};
use coordinode_core::graph::types::VectorMetric;

/// A merge across partitions ranks equal scores by id: the merged map's
/// iteration order is arbitrary, and the result must not follow it. The
/// nearer occurrence of an id replicated to two partitions wins, and a later
/// farther occurrence does not replace it.
#[test]
fn a_merge_ranks_equal_scores_by_id_and_keeps_the_nearer_occurrence() {
    let mut best = HashMap::new();
    let tied: Vec<SearchResult> = (0..50u64)
        .rev()
        .map(|id| SearchResult { id, score: 1.0 })
        .collect();
    VectorIndexRegistry::accumulate_best(&mut best, tied);
    VectorIndexRegistry::accumulate_best(
        &mut best,
        vec![
            SearchResult { id: 7, score: 0.5 },
            SearchResult { id: 3, score: 2.0 },
            SearchResult {
                id: 100,
                score: 3.0,
            },
        ],
    );

    let merged = VectorIndexRegistry::finalize_merge(best, 51);
    let ids: Vec<u64> = merged.iter().map(|r| r.id).collect();
    let mut expected = vec![7];
    expected.extend((0..50u64).filter(|id| *id != 7));
    expected.push(100);
    assert_eq!(ids, expected);
    assert_eq!(merged[0].score, 0.5, "the nearer occurrence of id 7 wins");
    assert_eq!(merged[3].score, 1.0, "the farther occurrence of id 3 loses");
}
use std::sync::Arc;

/// Test-double router: two partitions split on the sign of the first
/// coordinate; a near-zero first coordinate (`|x| < 0.5`) is a boundary
/// point replicated to BOTH partitions (closure replication) and a
/// boundary query fans out to both (adaptive fan-out). Deterministic, no
/// EE dependency.
struct TwoPartitionRouter;

impl VectorShardRouter for TwoPartitionRouter {
    fn assign(&self, v: &[f32]) -> PartitionSet {
        let x = v.first().copied().unwrap_or(0.0);
        let mut s = PartitionSet::new();
        if x.abs() < 0.5 {
            s.push(0);
            s.push(1);
        } else if x < 0.0 {
            s.push(0);
        } else {
            s.push(1);
        }
        s
    }

    fn route(&self, q: &[f32], _top_m: usize) -> PartitionSet {
        self.assign(q)
    }

    fn n_partitions(&self) -> usize {
        2
    }
}

/// One partition taking every vector.
struct OnePartitionRouter;

impl VectorShardRouter for OnePartitionRouter {
    fn assign(&self, _: &[f32]) -> PartitionSet {
        let mut partitions = PartitionSet::new();
        partitions.push(0);
        partitions
    }

    fn route(&self, query: &[f32], _: usize) -> PartitionSet {
        self.assign(query)
    }

    fn n_partitions(&self) -> usize {
        1
    }
}

fn test_config() -> VectorIndexConfig {
    VectorIndexConfig {
        dimensions: 3,
        metric: VectorMetric::Cosine,
        m: 16,
        ef_construction: 200,
        quantization: coordinode_vector::hnsw::QuantizationCodec::None,
        offload_vectors: false,
        ef_search: None,
        rerank_candidates: None,
    }
}

/// `reg`'s search under no query budget.
fn search(
    reg: &VectorIndexRegistry,
    label: &str,
    property: &str,
    query: &[f32],
    k: usize,
) -> Option<Vec<SearchResult>> {
    reg.search(
        (label, property),
        Reader::Any,
        query,
        k,
        &mut coordinode_core::budget::Unmetered,
    )
    .expect("an evaluable query")
}

/// `reg`'s filtered search under no query budget.
fn search_visible(
    reg: &VectorIndexRegistry,
    query: &[f32],
    k: usize,
    is_visible: impl Fn(u64) -> bool,
) -> Option<Vec<SearchResult>> {
    reg.search_with_visibility(
        ("Doc", "embedding"),
        Reader::Any,
        query,
        k,
        is_visible,
        &mut coordinode_core::budget::Unmetered,
    )
    .expect("an evaluable query")
}

/// The vector index `name` as the index numbered `raw`, serving from
/// generation `raw`: the registry is driven without a catalog here.
fn hnsw(raw: u64, name: &str, label: &str, property: &str) -> IndexDefinition {
    crate::index::IndexDescriptor::hnsw(name, label, property, test_config()).bind(
        crate::index::IndexId::from_raw(raw),
        GenerationId::from_raw(raw),
    )
}

#[test]
fn register_and_lookup() {
    let reg = VectorIndexRegistry::new();
    let def = hnsw(1, "movie_embedding", "Movie", "embedding");

    reg.register(def);

    assert!(reg.has_index("Movie", "embedding"));
    assert!(!reg.has_index("Movie", "title"));
    assert!(!reg.has_index("User", "embedding"));
    assert_eq!(reg.len(), 1);
}

/// A truth tier in memory that counts what it is given and can refuse it.
#[derive(Default)]
struct CountingTier {
    vectors: std::sync::Mutex<HashMap<u64, Vec<f32>>>,
    puts: AtomicUsize,
    refuses: AtomicBool,
}

impl VectorTierStorage for CountingTier {
    fn put_f32(&self, _: u32, _: u32, id: u64, vector: &[f32]) -> Result<(), VectorTierError> {
        if self.refuses.load(Ordering::Relaxed) {
            return Err("the device is full".into());
        }
        self.puts.fetch_add(1, Ordering::Relaxed);
        self.vectors
            .lock()
            .expect("vectors")
            .insert(id, vector.to_vec());
        Ok(())
    }

    fn multi_get_f32(
        &self,
        _: u32,
        _: u32,
        ids: &[u64],
    ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError> {
        let vectors = self.vectors.lock().expect("vectors");
        Ok(ids.iter().map(|id| vectors.get(id).cloned()).collect())
    }

    fn rewrites(&self) -> u64 {
        0
    }
}

/// A registry over a counting tier, with an L2 index `Doc.embedding` serving
/// from generation 1.
fn over_a_tier() -> (VectorIndexRegistry, Arc<CountingTier>) {
    let tier = Arc::new(CountingTier::default());
    let mut reg = VectorIndexRegistry::new();
    reg.tier_backend = Some(tier.clone());
    reg.register_with_tier(over_a_tier_def(1), reg.tier_handle(1, 1));
    (reg, tier)
}

fn over_a_tier_def(raw: u64) -> IndexDefinition {
    let mut def = hnsw(raw, "emb", "Doc", "embedding");
    let config = def.vector_config.as_mut().expect("a vector index");
    config.metric = VectorMetric::L2;
    def
}

fn item(id: u64, vector: [f32; 3]) -> (NodeId, Vec<f32>) {
    (NodeId::from_raw(id), vector.to_vec())
}

/// A commit that changed another property of the node leaves its vector as
/// the index has it: nothing is written for it again.
#[test]
fn a_vector_the_index_holds_is_not_stored_again() {
    let (reg, tier) = over_a_tier();
    let items = vec![item(7, [1.0, 0.0, 0.0]), item(8, [0.0, 1.0, 0.0])];
    let store = |items: &[(NodeId, Vec<f32>)]| {
        reg.store_vectors(("Doc", "embedding"), items, TierState::MatchesGraph)
            .expect("the tier takes them")
    };
    assert!(store(&items));
    reg.on_vectors_written("Doc", "embedding", items.clone())
        .expect("an admitted vector");
    assert_eq!(tier.puts.load(Ordering::Relaxed), 2);

    let changed = [item(7, [1.0, 0.0, 0.0]), item(8, [0.0, 0.0, 1.0])];
    assert!(store(&changed));
    assert_eq!(
        tier.puts.load(Ordering::Relaxed),
        3,
        "the changed one alone"
    );
    let held = tier.multi_get_f32(1, 1, &[7, 8]).expect("read");
    assert_eq!(held, [Some(vec![1.0, 0.0, 0.0]), Some(vec![0.0, 0.0, 1.0])]);
}

/// A repair of the tier may have read the node at a vector written between two
/// equal ones, which the graph never took: that the graph holds a vector says
/// nothing of the tier then, and it is stored; once the caller knows the two
/// to agree again, nothing is. Bug prevented: the one the repair left stayed
/// in the tier for good.
#[test]
fn a_vector_the_index_holds_is_stored_again_after_a_repair_of_the_tier() {
    let (reg, tier) = over_a_tier();
    let items = [item(7, [1.0, 0.0, 0.0])];
    let store = |state| {
        let stored = reg.store_vectors(("Doc", "embedding"), &items, state);
        assert!(stored.expect("the tier takes it"));
        tier.multi_get_f32(1, 1, &[7]).expect("read").remove(0)
    };
    store(TierState::MatchesGraph);
    reg.on_vectors_written("Doc", "embedding", items.to_vec())
        .expect("an admitted vector");

    tier.put_f32(1, 1, 7, &[0.0, 1.0, 0.0]).expect("repaired");
    assert_eq!(store(TierState::RepairedSince), Some(vec![1.0, 0.0, 0.0]));
    let puts = tier.puts.load(Ordering::Relaxed);
    store(TierState::MatchesGraph);
    assert_eq!(tier.puts.load(Ordering::Relaxed), puts);
}

/// While a build owns the index it stores what it reads itself: whoever
/// follows the commits is told to leave the vectors to it.
#[test]
fn vectors_of_an_index_being_built_are_left_to_the_build() {
    let (reg, tier) = over_a_tier();
    let claim = reg
        .register_for_build(over_a_tier_def(2), reg.tier_handle(1, 1))
        .expect("a newer generation");
    let items = [item(7, [1.0, 0.0, 0.0])];
    // Of a tier repaired as well: the build itself makes up for that.
    for state in [TierState::MatchesGraph, TierState::RepairedSince] {
        let stored = reg.store_vectors(("Doc", "embedding"), &items, state);
        assert!(!stored.expect("no failure"));
    }
    assert_eq!(tier.puts.load(Ordering::Relaxed), 0);
    drop(claim);
}

/// A replaced or removed index's tier is let go of with it, so that what
/// still fills its graph writes nothing under the keys of the one after it;
/// the one registered now goes on.
#[test]
fn an_index_replaced_or_removed_lets_its_tier_go() {
    let (reg, tier) = over_a_tier();
    let taken = |reg: &VectorIndexRegistry| {
        let (_, _, tier) = reg.graph_to_fill("Doc", "embedding").expect("registered");
        tier.expect("over a tier")
    };
    let vector: &[f32] = &[1.0, 0.0, 0.0];
    let first = taken(&reg);
    assert!(first.store([(7, vector)]).expect("store"));

    reg.register_with_tier(over_a_tier_def(2), reg.tier_handle(1, 1));
    let second = taken(&reg);
    assert!(!first.store([(8, vector)]).expect("no failure"));
    assert!(second.store([(9, vector)]).expect("store"));

    reg.unregister("Doc", "embedding");
    assert!(!second.store([(10, vector)]).expect("no failure"));
    let held = tier.multi_get_f32(1, 1, &[7, 8, 9, 10]).expect("read");
    let held: Vec<bool> = held.iter().map(Option::is_some).collect();
    assert_eq!(held, [true, false, true, false]);
}

/// What the tier refuses is an error to the caller, who then does not take
/// the vector into the graph.
#[test]
fn a_vector_the_tier_refuses_is_reported() {
    let (reg, tier) = over_a_tier();
    tier.refuses.store(true, Ordering::Relaxed);
    let items = [item(7, [1.0, 0.0, 0.0])];
    let refused = reg
        .store_vectors(("Doc", "embedding"), &items, TierState::MatchesGraph)
        .expect_err("the tier refuses");
    assert_eq!(refused.to_string(), "the device is full");
}

/// A graph under the test configuration, holding `vector` as node `id`.
fn graph_holding(id: u64, vector: Vec<f32>) -> HnswIndex {
    let mut graph = HnswIndex::new(HnswConfig {
        metric: VectorMetric::Cosine,
        ..HnswConfig::default()
    });
    graph
        .insert(id, vector)
        .expect("the graph takes its first vector");
    graph
}

/// A filled graph whose vectors have another dimension than the definition
/// declares does not take the place of the index that serves: published as
/// ready, it could take no vector of the declared dimension. The index
/// before it goes on with its graph, health, definition and record of what
/// it holds.
#[test]
fn a_filled_graph_of_another_dimension_leaves_the_index_serving() {
    let carriers = Some(crate::index::membership::LabelCarriers::stored_only(
        coordinode_core::schema::label_id::LabelId::new(1).expect("label id"),
    ));
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    reg.on_vector_written("Doc", NodeId::from_raw(7), "embedding", &[1.0, 0.0, 0.0])
        .expect("a vector of the declared dimension");
    reg.record_built("Doc", "embedding", carriers);
    let graph = reg.get("Doc", "embedding").expect("registered");
    let health = reg.health_handle("Doc", "embedding").expect("registered");
    let held = reg.held_at("Doc", "embedding");
    assert!(held.is_some(), "what the graph holds is recorded");

    assert_eq!(
        reg.register_with_index(
            hnsw(2, "emb", "Doc", "embedding"),
            graph_holding(9, vec![1.0, 0.0]),
        ),
        Err(VectorDomainError::DimensionMismatch { left: 2, right: 3 }),
    );

    let serving = reg.get("Doc", "embedding").expect("still registered");
    assert!(Arc::ptr_eq(&graph, &serving), "the graph was replaced");
    let signal = reg
        .health_handle("Doc", "embedding")
        .expect("still registered");
    assert!(Arc::ptr_eq(&health, &signal), "the health was replaced");
    assert_eq!(
        reg.get_definition("Doc", "embedding")
            .map(|def| def.generation),
        Some(GenerationId::from_raw(1)),
    );
    assert_eq!(reg.held_at("Doc", "embedding"), held);
    let hits = search(&reg, "Doc", "embedding", &[1.0, 0.0, 0.0], 1).expect("answered");
    assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [7]);
    reg.on_vector_written("Doc", NodeId::from_raw(8), "embedding", &[0.0, 1.0, 0.0])
        .expect("the index still takes the declared dimension");
}

/// A filled graph takes the place of the index before it when its vectors
/// have the declared dimension, and when the definition declares none, and
/// then takes further vectors of its own dimension alone.
#[test]
fn a_filled_graph_of_the_declared_or_no_dimension_is_registered() {
    for declared in [2, 0] {
        let config = VectorIndexConfig {
            dimensions: declared,
            ..test_config()
        };
        let reg = VectorIndexRegistry::new();
        reg.register(hnsw(1, "emb", "Doc", "embedding"));
        let def = crate::index::IndexDescriptor::hnsw("emb", "Doc", "embedding", config).bind(
            crate::index::IndexId::from_raw(2),
            GenerationId::from_raw(2),
        );
        assert_eq!(
            reg.register_with_index(def, graph_holding(9, vec![1.0, 0.0])),
            Ok(()),
            "declared {declared}"
        );
        assert!(
            reg.health_snapshot("Doc", "embedding")
                .is_some_and(|health| health.is_ready())
        );
        reg.on_vector_written("Doc", NodeId::from_raw(8), "embedding", &[0.0, 1.0])
            .expect("a vector of the graph's dimension");
        assert_eq!(
            reg.on_vector_written("Doc", NodeId::from_raw(6), "embedding", &[0.0, 1.0, 0.0]),
            Err(AdmissionError {
                id: 6,
                error: VectorDomainError::DimensionMismatch { left: 3, right: 2 },
            }),
            "declared {declared}"
        );
        let hits = search(&reg, "Doc", "embedding", &[1.0, 0.0], 2).expect("answered");
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [9, 8]);
    }
}

/// A generation is registered for its build once. `CREATE VECTOR INDEX` and
/// the member's own catalog follower both register the definition it
/// published; a second registration that replaced the graph and its health
/// signal left a search reading a graph no build was filling, while the
/// running build filled the one no longer served.
#[test]
fn registering_a_generation_for_its_build_twice_keeps_the_first() {
    let reg = VectorIndexRegistry::new();
    let def = hnsw(7, "doc_embedding", "Doc", "embedding");

    let claim = reg.register_for_build(def.clone(), None);
    assert!(claim.is_some());
    let graph = reg.get("Doc", "embedding").expect("graph");
    let health = reg.health_handle("Doc", "embedding").expect("health");

    assert!(reg.register_for_build(def, None).is_none());
    assert!(Arc::ptr_eq(
        &graph,
        &reg.get("Doc", "embedding").expect("graph")
    ));
    assert!(Arc::ptr_eq(
        &health,
        &reg.health_handle("Doc", "embedding").expect("health")
    ));

    // A new generation of the index is a new graph.
    assert!(
        reg.register_for_build(hnsw(8, "doc_embedding", "Doc", "embedding"), None)
            .is_some()
    );
    assert!(!Arc::ptr_eq(
        &graph,
        &reg.get("Doc", "embedding").expect("graph")
    ));
}

/// The executor of a dropped index can come to register it after the index
/// created in its place is registered. That one keeps its graph, its signal
/// and its build, and the executor letting its own index go leaves it alone.
/// Bug prevented: the earlier generation took the later one's place, went
/// away with its executor, and left the stored index unregistered.
#[test]
fn a_generation_never_displaces_a_later_one() {
    let reg = VectorIndexRegistry::new();
    let (dropped, created) = (
        hnsw(7, "doc_embedding", "Doc", "embedding"),
        hnsw(8, "doc_embedding", "Doc", "embedding"),
    );
    let claim = reg.register_for_build(created.clone(), None);
    assert!(claim.is_some());
    let graph = reg.get("Doc", "embedding").expect("graph");
    let health = reg.health_handle("Doc", "embedding").expect("health");

    assert!(reg.register_for_build(dropped.clone(), None).is_none());
    assert!(!reg.is_building(dropped.generation));
    assert!(!reg.unregister_index(dropped.id));

    let kept = reg.get_definition("Doc", "embedding").expect("registered");
    assert_eq!((kept.id, kept.generation), (created.id, created.generation));
    assert!(reg.is_building(created.generation));
    assert!(Arc::ptr_eq(
        &graph,
        &reg.get("Doc", "embedding").expect("graph")
    ));
    assert!(Arc::ptr_eq(
        &health,
        &reg.health_handle("Doc", "embedding").expect("health")
    ));
}

/// A reader finds a graph with its own signal, also while another index is
/// being put in its place, however that one is registered. Paired with the
/// next one's signal, the graph before it would be reported as fresh, and as
/// far built, as an index the reader never searched.
#[test]
fn a_graph_is_found_with_its_own_signal_while_it_is_replaced() {
    type Register = fn(&VectorIndexRegistry);
    let ways: [(&str, Register); 3] = [
        ("empty", |reg| {
            reg.register(hnsw(2, "emb", "Doc", "embedding"));
        }),
        ("filled", |reg| {
            reg.register_with_index(
                hnsw(2, "emb", "Doc", "embedding"),
                graph_holding(9, vec![1.0, 0.0, 0.0]),
            )
            .expect("of the declared dimension");
        }),
        ("partitioned", |reg| {
            reg.register_sharded(
                hnsw(2, "emb", "Doc", "embedding"),
                Arc::new(TwoPartitionRouter),
            );
        }),
    ];
    for (way, register) in ways {
        let reg = Arc::new(VectorIndexRegistry::new());
        reg.register(hnsw(1, "emb", "Doc", "embedding"));
        let before = reg.get("Doc", "embedding").expect("registered");
        reg.health_handle("Doc", "embedding")
            .expect("registered")
            .advance_indexed_hlc(1_000);

        let (found_tx, found) = std::sync::mpsc::channel();
        let (step_tx, step) = std::sync::mpsc::channel();
        let read = Arc::clone(&reg);
        WHILE_REGISTERING.set(Some(Box::new(move || {
            let reader = std::thread::spawn(move || {
                let serving = read.serving("Doc", "embedding");
                found_tx.send(serving).expect("the test waits");
            });
            // Either the reader is answered here, between the two, or it is
            // held until the registration is over.
            let early = found.recv_timeout(std::time::Duration::from_secs(1)).ok();
            step_tx
                .send((early, reader, found))
                .expect("the test waits");
        })));
        register(&reg);
        let (early, reader, found) = step.recv().expect("the step ran");
        let serving = match early {
            Some(serving) => serving,
            None => found.recv().expect("the reader is answered"),
        };
        reader.join().expect("the reader ends");

        let old = serving
            .graph
            .as_ref()
            .is_some_and(|graph| Arc::ptr_eq(graph, &before));
        assert_eq!(
            serving.health(),
            Some(IndexHealthState::Ready {
                indexed_hlc: if old { 1_000 } else { 0 }
            }),
            "{way}: with the graph {} it",
            if old { "before" } else { "after" }
        );
    }
}

/// What a search met stands for the state it began in, or is searched again.
/// A ready answer is of the whole graph: a filling begun meanwhile, ended or
/// not, takes that away under every policy. Where a read takes a graph being
/// filled, an answer given as such stands: neither the progress of the
/// filling, nor its end, nor a watermark has it searched again. A watermark
/// alone changes nothing for a ready one either. What a failed filling left
/// is no answer: nothing is to complete it.
#[test]
fn an_answer_stands_for_the_state_its_search_began_in() {
    type Step = fn(&VectorIndexRegistry, &HealthSignal);
    fn refill(reg: &VectorIndexRegistry, signal: &HealthSignal) {
        signal.report_rebuild_progress(0.0, 0);
        reg.record_built("Doc", "embedding", None);
    }
    let nothing: Step = |_, _| {};
    let rebuilding: Step = |reg, signal| {
        refill(reg, signal);
        signal.report_rebuild_progress(0.2, 100);
    };
    let further: Step = |_, signal| {
        signal.report_rebuild_progress(0.6, 50);
        signal.advance_indexed_hlc(9_000);
    };
    let folded: Step = |_, signal| signal.advance_indexed_hlc(9_000);
    let ended: Step = |_, signal| signal.mark_ready();
    let refilled: Step = |reg, signal| {
        refill(reg, signal);
        signal.mark_ready();
    };
    let failed: Step = |reg, signal| {
        refill(reg, signal);
        signal.mark_offline("a vector the metric cannot take");
    };
    // The policy, the state before the search, what happens during it, and
    // whether the answer stands.
    let cases = [
        ("ready, folds on", true, nothing, folded, true),
        ("ready, rebuild begins", true, nothing, rebuilding, false),
        ("ready, rebuilt", true, nothing, refilled, false),
        ("rebuilding, goes on", true, rebuilding, further, true),
        ("rebuilding, ends", true, rebuilding, ended, true),
        ("failed", true, failed, nothing, false),
        ("whole: folds on", false, nothing, folded, true),
        ("whole: rebuild begins", false, nothing, rebuilding, false),
        ("whole: rebuilt", false, nothing, refilled, false),
    ];
    for (case, partial, before, during, stands) in cases {
        let reg = VectorIndexRegistry::new();
        let mut def = hnsw(1, "emb", "Doc", "embedding");
        if partial {
            def.online_during_build = OnlineDuringBuild::PartialRecall;
        }
        reg.register(def);
        reg.record_built("Doc", "embedding", None);
        let signal = reg.health_handle("Doc", "embedding").expect("registered");
        before(&reg, &signal);
        let judged = reg.serving("Doc", "embedding");
        let state = judged.health();
        during(&reg, &signal);
        assert_eq!(
            reg.still_serves(("Doc", "embedding"), &judged, state.as_ref()),
            stands,
            "{case}"
        );
        // Another index in its place answers for itself, under any policy.
        reg.register(hnsw(2, "emb", "Doc", "embedding"));
        assert!(
            !reg.still_serves(("Doc", "embedding"), &judged, state.as_ref()),
            "{case}: replaced"
        );
    }
}

/// An index registered under a key takes the place of the one there whichever
/// layout either has: what a reader judges is what the search then asks. Left
/// in its own table, a partitioned one went on answering for the whole graph
/// registered after it.
#[test]
fn an_index_of_another_layout_takes_the_place_of_the_one_before() {
    let reg = VectorIndexRegistry::new();
    let write = |id: u64| {
        reg.on_vector_written("Doc", NodeId::from_raw(id), "embedding", &[1.0, 0.0, 0.0])
            .expect("a vector of the declared dimension");
    };
    let answered = || {
        let hits = search(&reg, "Doc", "embedding", &[1.0, 0.0, 0.0], 5).expect("answered");
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>()
    };
    // Whether the graph judged holds the node the search found.
    let judged_holds = |id: u64| {
        let graph = reg.serving("Doc", "embedding").graph.expect("registered");
        let graph = graph.read().expect("not poisoned");
        graph.contains(id)
    };
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    write(1);

    reg.register_sharded(
        hnsw(2, "emb", "Doc", "embedding"),
        Arc::new(OnePartitionRouter),
    );
    assert_eq!(reg.len(), 1, "one index under the key");
    write(2);
    assert_eq!(answered(), [2]);
    assert!(judged_holds(2));

    reg.register(hnsw(3, "emb", "Doc", "embedding"));
    assert_eq!(reg.len(), 1, "one index under the key");
    write(3);
    assert_eq!(answered(), [3]);
    assert!(judged_holds(3));
}

/// A cancel arriving while another cancel of the same build is still waiting
/// for it returns only once the build has stopped: a DROP racing the takeover
/// of a rebuild must not go on while the build can still write.
#[test]
fn a_second_cancel_waits_for_the_build_the_first_is_joining() {
    let reg = VectorIndexRegistry::new();
    let def = hnsw(9, "doc_embedding", "Doc", "embedding");
    let claim = reg.register_for_build(def.clone(), None).expect("claim");
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (started_tx, started) = std::sync::mpsc::channel::<()>();
    let (seen_tx, seen) = std::sync::mpsc::channel::<()>();
    let flag = Arc::clone(&stopped);
    reg.spawn_build(claim, "test-build".to_string(), move |token| {
        started_tx.send(()).expect("the test waits");
        while !token.is_cancelled() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        seen_tx.send(()).expect("the test waits");
        // Still winding down, as a fold chunk under way finishes.
        std::thread::sleep(std::time::Duration::from_millis(200));
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
    })
    .expect("spawn the build");
    // Cancelled before it started, the build would never run at all.
    started
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the build starts");
    std::thread::scope(|scope| {
        let first = scope.spawn(|| reg.cancel_build(def.generation));
        seen.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the build sees the first cancel");
        assert!(
            reg.cancel_build(def.generation),
            "the second cancel found no build while the first was waiting for it"
        );
        assert!(
            stopped.load(std::sync::atomic::Ordering::SeqCst),
            "the second cancel returned while the build was still running"
        );
        assert!(first.join().expect("first cancel"));
    });
}

/// A cancel and a claim taking the cancelled build's index over race: the
/// cancel chose the claim's build, and before it stops it, the index moves
/// into another claim. The cancel must stop the build that owns the index
/// when it returns, or refuse the move; it never returns while another
/// build goes on filling the index it cancelled.
#[test]
fn a_cancel_racing_an_absorb_stops_the_build_that_took_the_index() {
    let reg = VectorIndexRegistry::new();
    let taken = hnsw(10, "doc_embedding", "Doc", "embedding");
    let taker = hnsw(11, "img_pixels", "Img", "pixels");
    let claim = reg.register_for_build(taken.clone(), None).expect("claim");
    let mut absorber = reg.register_for_build(taker, None).expect("claim");
    let (reached_tx, reached) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_CANCEL_WAIT.lock() = Some(Box::new(move || {
        reached_tx.send(()).expect("the test waits");
        // Until the test lets it go: nothing is sent, the drop ends it.
        while released.recv().is_ok() {}
    }));
    std::thread::scope(|scope| {
        let cancel = scope.spawn(|| reg.cancel_build(taken.generation));
        reached
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the cancel chooses the build to stop");
        let moved = absorber.absorb(claim);
        drop(release);
        assert!(cancel.join().expect("cancel"), "a build owned the index");
        assert!(
            !moved || absorber.token().is_cancelled(),
            "the cancel returned while the claim that took the index over still builds it"
        );
    });
}

#[test]
fn health_tracks_state_and_freshness_watermark() {
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "movie_embedding", "Movie", "embedding"));

    // Freshly registered → Ready with a zero watermark.
    assert_eq!(
        reg.health_snapshot("Movie", "embedding"),
        Some(IndexHealthState::Ready { indexed_hlc: 0 })
    );
    // Unknown index → no health.
    assert!(reg.health_snapshot("Movie", "missing").is_none());

    // The worker claims for each maintained index on its own.
    let mut visited = Vec::new();
    reg.for_each_maintained(|key, health, held| {
        assert!(health.is_ready() && held.is_none());
        health.advance_indexed_hlc(4_200);
        visited.push(key.clone());
    });
    assert_eq!(visited, [("Movie".to_string(), "embedding".to_string())]);
    assert_eq!(
        reg.health_snapshot("Movie", "embedding"),
        Some(IndexHealthState::Ready { indexed_hlc: 4_200 })
    );

    // Rebuild keeps the already-folded watermark.
    reg.report_health_rebuild("Movie", "embedding", 0.42, 1_000);
    let snap = reg.health_snapshot("Movie", "embedding");
    assert!(
        matches!(snap, Some(IndexHealthState::Rebuilding { .. })),
        "expected Rebuilding, got {snap:?}"
    );
    if let Some(IndexHealthState::Rebuilding {
        progress,
        indexed_hlc,
        ..
    }) = snap
    {
        assert!((progress - 0.42).abs() < 1e-3);
        assert_eq!(indexed_hlc, 4_200);
    }

    // Completion returns to Ready, watermark intact.
    reg.mark_health_ready("Movie", "embedding");
    assert_eq!(
        reg.health_snapshot("Movie", "embedding"),
        Some(IndexHealthState::Ready { indexed_hlc: 4_200 })
    );

    // Unregister drops the health entry.
    reg.unregister("Movie", "embedding");
    assert!(reg.health_snapshot("Movie", "embedding").is_none());
}

#[test]
fn search_empty_index_returns_empty() {
    let reg = VectorIndexRegistry::new();
    let def = hnsw(1, "movie_embedding", "Movie", "embedding");
    reg.register(def);

    let results = search(&reg, "Movie", "embedding", &[1.0, 0.0, 0.0], 10);
    assert!(results.is_some());
    assert!(results.unwrap().is_empty());
}

#[test]
fn insert_and_search() {
    let reg = VectorIndexRegistry::new();
    let def = hnsw(1, "movie_embedding", "Movie", "embedding");
    reg.register(def);

    // Insert vectors
    for (id, vector) in [
        (1, [1.0, 0.0, 0.0]),
        (2, [0.0, 1.0, 0.0]),
        (3, [0.9, 0.1, 0.0]),
    ] {
        reg.on_vector_written("Movie", NodeId::from_raw(id), "embedding", &vector)
            .unwrap();
    }

    // Search for vector closest to [1.0, 0.0, 0.0]
    let results = search(&reg, "Movie", "embedding", &[1.0, 0.0, 0.0], 2)
        .expect("search should return results");

    assert_eq!(results.len(), 2);
    // Node 1 should be closest (exact match), then node 3
    assert_eq!(results[0].id, 1);
    assert_eq!(results[1].id, 3);
}

#[test]
fn indexes_for_label() {
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "movie_embed", "Movie", "embedding"));
    reg.register(hnsw(2, "movie_thumb", "Movie", "thumbnail_vec"));
    reg.register(hnsw(3, "user_embed", "User", "embedding"));

    let movie_idxs = reg.indexes_for_label("Movie");
    assert_eq!(movie_idxs.len(), 2);

    let user_idxs = reg.indexes_for_label("User");
    assert_eq!(user_idxs.len(), 1);
}

#[test]
fn unregister() {
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "movie_embed", "Movie", "embedding"));
    assert!(reg.has_index("Movie", "embedding"));

    reg.unregister("Movie", "embedding");
    assert!(!reg.has_index("Movie", "embedding"));
    assert_eq!(reg.len(), 0);
}

#[test]
fn no_index_search_returns_none() {
    let reg = VectorIndexRegistry::new();
    let results = search(&reg, "Movie", "embedding", &[1.0, 0.0, 0.0], 10);
    assert!(results.is_none());
}

#[test]
fn register_sharded_marks_label_sharded() {
    let reg = VectorIndexRegistry::new();
    reg.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    assert!(reg.is_sharded("Doc", "embedding"));
    assert!(reg.has_index("Doc", "embedding"));
    // A sharded key lives in the sharded map, not the single-index map.
    assert!(reg.get("Doc", "embedding").is_none());
    assert_eq!(reg.len(), 1);

    // Unregister clears the sharded entry too.
    reg.unregister("Doc", "embedding");
    assert!(!reg.is_sharded("Doc", "embedding"));
    assert!(!reg.has_index("Doc", "embedding"));
}

#[test]
fn unsharded_register_is_not_sharded() {
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    assert!(!reg.is_sharded("Doc", "embedding"));
    assert!(reg.get("Doc", "embedding").is_some());
}

#[test]
fn sharded_search_matches_single_index_top1() {
    let vectors = [
        (1u64, vec![-1.0, 0.0, 0.0]),
        (2, vec![-0.9, 0.1, 0.0]),
        (3, vec![-0.8, 0.0, 0.1]),
        (4, vec![1.0, 0.0, 0.0]),
        (5, vec![0.9, 0.1, 0.0]),
        (6, vec![0.8, 0.0, 0.1]),
    ];

    // Single-index baseline.
    let single = VectorIndexRegistry::new();
    single.register(hnsw(1, "emb", "Doc", "embedding"));
    single
        .bulk_insert("Doc", "embedding", vectors.iter().cloned())
        .unwrap();

    // Sharded index, 2 partitions split on the first-coord sign.
    let sharded = VectorIndexRegistry::new();
    sharded.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    sharded
        .bulk_insert("Doc", "embedding", vectors.iter().cloned())
        .unwrap();

    for q in [vec![-1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]] {
        let base = search(&single, "Doc", "embedding", &q, 1).unwrap();
        let sh = search(&sharded, "Doc", "embedding", &q, 1).unwrap();
        assert_eq!(sh.len(), 1);
        assert_eq!(
            sh[0].id, base[0].id,
            "sharded top-1 must match the single-index baseline"
        );
    }
}

#[test]
fn sharded_dedup_replicated_boundary_id() {
    let reg = VectorIndexRegistry::new();
    reg.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    // id 7 sits on the boundary (|x| < 0.5) -> replicated into BOTH
    // partitions; id 4 lands only in the positive partition.
    reg.bulk_insert(
        "Doc",
        "embedding",
        [(4u64, vec![1.0, 0.0, 0.0]), (7, vec![0.0, 1.0, 0.0])].into_iter(),
    )
    .unwrap();
    // The boundary query fans out to both partitions, so id 7 is found in
    // each; the merge must dedup it to a single result.
    let results = search(&reg, "Doc", "embedding", &[0.0, 1.0, 0.0], 10).unwrap();
    let sevens = results.iter().filter(|r| r.id == 7).count();
    assert_eq!(sevens, 1, "a replicated id must appear once after merge");
}

/// A scattered search holds the merge of its partitions' answers within the
/// statement's budget: after each partition answers, its results are charged
/// as merge scratch (an id and a score each) before they join the merge.
#[test]
fn a_scattered_search_charges_the_merge_of_its_partitions() {
    /// Records the scratch each step asks for.
    #[derive(Default)]
    struct Recorded(Vec<u64>);
    impl coordinode_core::budget::Meter for Recorded {
        type Stop = core::convert::Infallible;
        fn work(&mut self, _units: u64) -> Result<(), Self::Stop> {
            Ok(())
        }
        fn scratch(&mut self, bytes: u64) -> Result<(), Self::Stop> {
            self.0.push(bytes);
            Ok(())
        }
    }

    let reg = VectorIndexRegistry::new();
    reg.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    // id 7 is on the boundary, in both partitions; id 4 only in the second.
    reg.bulk_insert(
        "Doc",
        "embedding",
        [(4u64, vec![1.0, 0.0, 0.0]), (7, vec![0.0, 1.0, 0.0])].into_iter(),
    )
    .unwrap();
    let mut recorded = Recorded::default();
    let found = reg
        .search(
            ("Doc", "embedding"),
            Reader::Any,
            &[0.0, 1.0, 0.0],
            10,
            &mut recorded,
        )
        .unwrap();
    assert_eq!(found.map(|r| r.len()), Some(2));
    // The boundary query reaches the first partition (one answer) and then
    // the second (two answers); each is charged before it is merged.
    let entry = core::mem::size_of::<(u64, f64)>() as u64;
    assert!(recorded.0.contains(&entry), "{:?}", recorded.0);
    assert_eq!(recorded.0.last(), Some(&(2 * entry)), "{:?}", recorded.0);
}

#[test]
fn sharded_search_with_visibility_filters_hidden_ids() {
    let reg = VectorIndexRegistry::new();
    reg.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    reg.bulk_insert(
        "Doc",
        "embedding",
        [
            (1u64, vec![-1.0, 0.0, 0.0]),
            (2, vec![-0.9, 0.1, 0.0]),
            (4, vec![1.0, 0.0, 0.0]),
        ]
        .into_iter(),
    )
    .unwrap();

    // The query routes to the negative partition {1, 2}. Hiding id 1 must
    // prune it from the scatter-gathered, merged result.
    let filtered = search_visible(&reg, &[-1.0, 0.0, 0.0], 5, |id| id != 1).unwrap();
    assert!(
        filtered.iter().all(|r| r.id != 1),
        "hidden id must not appear in sharded filtered search"
    );
    assert!(
        filtered.iter().any(|r| r.id == 2),
        "a visible neighbour is still returned"
    );

    // Unfiltered, the exact match (id 1) is the top hit through the
    // sharded visibility path.
    let unfiltered = search_visible(&reg, &[-1.0, 0.0, 0.0], 5, |_| true).unwrap();
    assert_eq!(
        unfiltered[0].id, 1,
        "unfiltered sharded top-1 is the exact match"
    );
}

/// The check a write is refused with before it commits: the declared
/// dimension holds before the index has any vector, a zero vector is refused
/// under cosine, and the check changes nothing.
#[test]
fn admission_checks_the_declared_dimension_and_the_metric() {
    use coordinode_vector::hnsw::VectorDomainError;
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    let check = |v: &[f32]| CommittedVectors::new(&reg).check("Doc", "embedding", v);

    assert_eq!(
        check(&[1.0, 0.0]),
        Err(VectorDomainError::DimensionMismatch { left: 2, right: 3 }),
        "the declared width binds before any vector is indexed"
    );
    assert_eq!(
        check(&[0.0, 0.0, 0.0]),
        Err(VectorDomainError::ZeroVectorCosine)
    );
    assert_eq!(
        check(&[0.0, f32::NAN, 1.0]),
        Err(VectorDomainError::NonFinite { index: 1 })
    );
    assert_eq!(
        check(&[0.0, 1e-30, 0.0]),
        Ok(()),
        "a tiny nonzero vector has a direction"
    );
    assert_eq!(
        reg.get("Doc", "embedding").unwrap().read().unwrap().len(),
        0
    );
    // No index, nothing to check.
    assert_eq!(
        CommittedVectors::new(&reg).check("Doc", "other", &[0.0]),
        Ok(())
    );
}

/// The vectors of one commit fix the dimension of an index that has none
/// among themselves, each index its own: the first binds the others, also
/// once another commit has given the index another dimension meanwhile. What
/// one commit was held to is nothing to the next.
#[test]
fn the_first_vector_of_a_commit_binds_the_others() {
    use coordinode_vector::hnsw::VectorDomainError;
    let undeclared = |id, name, property| {
        let mut def = hnsw(id, name, "Doc", property);
        if let Some(config) = def.vector_config.as_mut() {
            config.dimensions = 0;
        }
        def
    };
    let reg = VectorIndexRegistry::new();
    reg.register(undeclared(1, "emb", "embedding"));
    reg.register(undeclared(2, "title", "title"));
    let mismatch = |left, right| Err(VectorDomainError::DimensionMismatch { left, right });

    let mut commit = CommittedVectors::new(&reg);
    assert_eq!(commit.check("Doc", "embedding", &[1.0, 0.0]), Ok(()));
    assert_eq!(commit.check("Doc", "title", &[1.0, 0.0, 0.0]), Ok(()));
    assert_eq!(commit.check("Doc", "embedding", &[0.0, 1.0]), Ok(()));
    assert_eq!(
        commit.check("Doc", "embedding", &[1.0, 0.0, 0.0]),
        mismatch(3, 2)
    );
    assert_eq!(
        CommittedVectors::new(&reg).check("Doc", "embedding", &[1.0, 0.0, 0.0]),
        Ok(()),
        "no vector of another commit was indexed"
    );

    reg.on_vector_written("Doc", NodeId::from_raw(1), "embedding", &[1.0, 0.0, 0.0])
        .expect("the index has no dimension yet");
    assert_eq!(
        commit.check("Doc", "embedding", &[0.0, 1.0]),
        mismatch(2, 3)
    );
    assert_eq!(
        commit.check("Doc", "embedding", &[0.0, 1.0, 0.0]),
        mismatch(3, 2)
    );
}

/// `(label, property)` = Doc.embedding, partitioned into one, of `dimensions`
/// under `metric`.
fn one_partition_of(reg: &VectorIndexRegistry, id: u64, metric: VectorMetric, dimensions: u32) {
    let mut def = hnsw(id, "emb", "Doc", "embedding");
    let config = def.vector_config.as_mut().expect("a vector index");
    config.metric = metric;
    config.dimensions = dimensions;
    reg.register_sharded(def, Arc::new(OnePartitionRouter));
}

/// A zero vector of two components, node 1's, brought by `bring` to a cosine
/// index of two dimensions that becomes a Euclidean one of three meanwhile.
/// Neither takes it: the first for its metric, the second for its length.
/// Judged by the dimension of the first and the metric of the second it would
/// pass, and fix the dimension of a graph declared with another.
fn neither_of_two_registrations_takes(
    bring: impl FnOnce(&VectorIndexRegistry) -> Result<(), coordinode_vector::hnsw::VectorDomainError>,
) {
    use coordinode_vector::hnsw::VectorDomainError;
    let reg = Arc::new(VectorIndexRegistry::new());
    one_partition_of(&reg, 1, VectorMetric::Cosine, 2);
    let replaced = Arc::clone(&reg);
    WHILE_ADMITTING.set(Some(Box::new(move || {
        one_partition_of(&replaced, 2, VectorMetric::L2, 3);
    })));
    let judged = bring(&reg);
    let registered: Vec<_> = reg
        .all_definitions()
        .iter()
        .filter_map(|def| def.vector_config.as_ref())
        .map(|config| (config.metric, config.dimensions))
        .collect();
    assert_eq!(
        registered,
        [(VectorMetric::L2, 3)],
        "the index was replaced while the vector was judged"
    );
    assert!(
        matches!(
            judged,
            Err(VectorDomainError::ZeroVectorCosine
                | VectorDomainError::DimensionMismatch { left: 2, right: 3 })
        ),
        "one of the two indexes refuses it: {judged:?}"
    );
    assert!(!reg.holds("Doc", "embedding", NodeId::from_raw(1)));
    assert_eq!(
        reg.on_vector_written("Doc", NodeId::from_raw(2), "embedding", &[0.0, 1.0, 0.0]),
        Ok(()),
        "the new index takes a vector of its dimension"
    );
    assert!(reg.holds("Doc", "embedding", NodeId::from_raw(2)));
}

/// The check before a commit holds a vector to the metric and the dimension
/// of one registration.
#[test]
fn a_vector_is_checked_against_one_registration_of_a_replaced_index() {
    neither_of_two_registrations_takes(|reg| {
        CommittedVectors::new(reg).check("Doc", "embedding", &[0.0, 0.0])
    });
}

/// An insertion holds a vector to the metric and the dimension of one
/// registration.
#[test]
fn a_vector_is_inserted_by_one_registration_of_a_replaced_index() {
    neither_of_two_registrations_takes(|reg| {
        reg.on_vector_written("Doc", NodeId::from_raw(1), "embedding", &[0.0, 0.0])
            .map_err(|refused| refused.error)
    });
}

/// [`TwoPartitionRouter`], whose first vector to be assigned waits in the
/// middle: `reached` tells of it and `released` lets it go on.
struct HeldRouter {
    steps: std::sync::Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
}

impl VectorShardRouter for HeldRouter {
    fn assign(&self, v: &[f32]) -> PartitionSet {
        let steps = self.steps.lock().expect("no step panics").take();
        if let Some((reached, released)) = steps {
            reached.send(()).expect("the test waits");
            released.recv().expect("the test lets it go on");
        }
        TwoPartitionRouter.assign(v)
    }

    fn route(&self, q: &[f32], top_m: usize) -> PartitionSet {
        TwoPartitionRouter.route(q, top_m)
    }

    fn n_partitions(&self) -> usize {
        TwoPartitionRouter.n_partitions()
    }
}

/// The partitions of an index declared without a dimension share the one its
/// first vector fixes. Of two first vectors written at once, of different
/// dimensions and to different partitions, one is taken and the other
/// refused: no partition has seen the other's, so neither graph would tell.
#[test]
fn two_first_vectors_fix_one_dimension_for_all_partitions() {
    use coordinode_vector::hnsw::VectorDomainError;
    let (reached, waits) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel();
    let mut def = hnsw(1, "emb", "Doc", "embedding");
    def.vector_config
        .as_mut()
        .expect("a vector index")
        .dimensions = 0;
    let reg = VectorIndexRegistry::new();
    reg.register_sharded(
        def,
        Arc::new(HeldRouter {
            steps: std::sync::Mutex::new(Some((reached, released))),
        }),
    );
    let write = |id: u64, vector: &[f32]| {
        reg.on_vector_written("Doc", NodeId::from_raw(id), "embedding", vector)
            .map_err(|refused| (refused.id, refused.error))
    };
    let (plane, space) = std::thread::scope(|threads| {
        let plane = threads.spawn(|| write(1, &[-1.0, 0.0]));
        waits.recv().expect("the first vector is being assigned");
        let space = write(2, &[1.0, 0.0, 0.0]);
        release.send(()).expect("the first vector waits");
        (plane.join().expect("the first write"), space)
    });
    let taken = [1, 2].map(|id| reg.holds("Doc", "embedding", NodeId::from_raw(id)));
    let mismatch =
        |id, left, right| Err((id, VectorDomainError::DimensionMismatch { left, right }));
    assert!(
        (plane == Ok(()) && space == mismatch(2, 3, 2) && taken == [true, false])
            || (space == Ok(()) && plane == mismatch(1, 2, 3) && taken == [false, true]),
        "one of the two is taken: {plane:?}, {space:?}, held {taken:?}"
    );
}

/// `(label, property)` = Doc.embedding of a Euclidean metric with no
/// dimension declared, as the index `raw`.
fn undeclared(raw: u64) -> IndexDefinition {
    let mut def = hnsw(raw, "emb", "Doc", "embedding");
    let config = def.vector_config.as_mut().expect("a vector index");
    config.metric = VectorMetric::L2;
    config.dimensions = 0;
    def
}

/// Register the index `raw` of [`undeclared`] in one graph or in partitions,
/// its dimension followed as the catalog has it.
fn follow_undeclared(reg: &VectorIndexRegistry, raw: u64, partitioned: bool) {
    reg.follow_dimension(&undeclared(raw));
    if partitioned {
        reg.register_sharded(undeclared(raw), Arc::new(TwoPartitionRouter));
    } else {
        reg.register(undeclared(raw));
    }
}

fn write(reg: &VectorIndexRegistry, id: u64, vector: &[f32]) -> Result<(), VectorDomainError> {
    reg.on_vector_written("Doc", NodeId::from_raw(id), "embedding", vector)
        .map_err(|refused| refused.error)
}

/// The dimension the catalog binds an index to holds against a first batch
/// admitted before it was known here and not inserted yet: no partition takes
/// a vector of another, and the next of the one bound goes in. Kept apart,
/// the two would each have been the dimension of some partition.
#[test]
fn a_bound_dimension_refuses_a_first_batch_admitted_before_it() {
    let (reached, waits) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel();
    let reg = VectorIndexRegistry::new();
    reg.follow_dimension(&undeclared(1));
    reg.register_sharded(
        undeclared(1),
        Arc::new(HeldRouter {
            steps: std::sync::Mutex::new(Some((reached, released))),
        }),
    );
    let admitted = std::thread::scope(|threads| {
        let admitted = threads.spawn(|| write(&reg, 1, &[-1.0, 0.0, 0.0]));
        waits.recv().expect("the first vector is being assigned");
        reg.take_dimension(crate::index::IndexId::from_raw(1), 2);
        release.send(()).expect("the first vector waits");
        admitted.join().expect("the first write")
    });
    assert_eq!(
        admitted,
        Err(VectorDomainError::DimensionMismatch { left: 3, right: 2 })
    );
    assert!(!reg.holds("Doc", "embedding", NodeId::from_raw(1)));
    for (id, vector) in [(2, [-1.0, 0.0]), (3, [1.0, 0.0])] {
        assert_eq!(write(&reg, id, &vector), Ok(()), "node {id}");
        assert!(reg.holds("Doc", "embedding", NodeId::from_raw(id)));
    }
    let health = reg.health_snapshot("Doc", "embedding").expect("health");
    assert!(health.is_ready(), "{health:?}");
}

/// What is told of an index that is gone does not reach the one that took its
/// place under the same label and property: neither the dimension it took,
/// nor that its survey failed, nor its removal. Of the new one each does, and
/// a dimension once taken stays whatever is told later.
#[test]
fn nothing_told_of_a_replaced_index_reaches_the_new_one() {
    let id = crate::index::IndexId::from_raw;
    for partitioned in [false, true] {
        let reg = VectorIndexRegistry::new();
        follow_undeclared(&reg, 1, partitioned);
        reg.take_dimension(id(1), 2);
        assert_eq!(reg.dimension_of(id(1)), Some(CatalogDimension::Bound(2)));
        reg.unregister("Doc", "embedding");
        assert_eq!(reg.dimension_of(id(1)), None, "gone with the index");
        follow_undeclared(&reg, 2, partitioned);

        reg.take_dimension(id(1), 2);
        reg.survey_met(&undeclared(1), 2);
        reg.survey_unended(&undeclared(1));
        assert!(!reg.unregister_index(id(1)));
        assert_eq!(reg.dimension_of(id(1)), None);
        assert_eq!(reg.dimension_of(id(2)), Some(CatalogDimension::Open));
        assert!(reg.has_index("Doc", "embedding"));

        reg.survey_met(&undeclared(2), 3);
        assert_eq!(reg.dimension_of(id(2)), Some(CatalogDimension::Surveyed(3)));
        reg.survey_unended(&undeclared(2));
        assert_eq!(reg.dimension_of(id(2)), Some(CatalogDimension::Unended));
        reg.survey_begins(&undeclared(2));
        assert_eq!(
            reg.dimension_of(id(2)),
            Some(CatalogDimension::Open),
            "another survey begins"
        );
        assert_eq!(write(&reg, 1, &[1.0, 0.0, 0.0]), Ok(()));

        reg.take_dimension(id(2), 3);
        reg.take_dimension(id(2), 2);
        reg.survey_met(&undeclared(2), 2);
        reg.survey_unended(&undeclared(2));
        reg.survey_begins(&undeclared(2));
        assert_eq!(reg.dimension_of(id(2)), Some(CatalogDimension::Bound(3)));
        assert_eq!(
            write(&reg, 2, &[1.0, 0.0]),
            Err(VectorDomainError::DimensionMismatch { left: 2, right: 3 })
        );
        assert!(reg.unregister_index(id(2)));
        assert!(!reg.has_index("Doc", "embedding"));
    }
}

/// A survey that failed before its index was registered here is known to the
/// registration that follows, so no commit waits for it. What is told of the
/// survey of an earlier generation, and a definition read before the later
/// one was followed, change nothing of the later one's.
#[test]
fn a_failed_survey_is_known_by_its_generation_before_the_index_is_registered() {
    let id = crate::index::IndexId::from_raw(1);
    let (earlier, mut later) = (undeclared(1), undeclared(1));
    later.generation = GenerationId::from_raw(earlier.generation.as_raw() + 1);
    let reg = VectorIndexRegistry::new();

    reg.survey_unended(&earlier);
    assert_eq!(reg.dimension_of(id), None, "not followed");

    reg.follow_dimension(&earlier);
    let seen = reg.held_changes().seen();
    reg.survey_unended(&earlier);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Unended));
    assert_ne!(reg.held_changes().seen(), seen, "nobody was woken");
    follow_undeclared(&reg, 1, false);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Unended));
    reg.survey_begins(&earlier);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Open));

    reg.follow_dimension(&later);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Open));
    reg.survey_unended(&earlier);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Open));
    reg.survey_unended(&later);
    reg.follow_dimension(&earlier);
    reg.survey_begins(&earlier);
    assert_eq!(reg.dimension_of(id), Some(CatalogDimension::Unended));
}

/// An index that takes its dimension while it is prepared for a change drops
/// the members the change alone brought when theirs is another, and refuses
/// the change naming the first of them; it goes on, ready, with the vectors
/// of its own dimension. Members of the same dimension stay, and so does the
/// change. Until the index learns of the dimension it says what the change
/// brings it, to that certification and no other.
#[test]
fn a_dimension_taken_while_a_change_is_prepared_refuses_the_change_it_does_not_fit() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_search::tantivy::Scope;
    let label = |raw| LabelId::new(raw).expect("label id");
    let base = Some(crate::index::membership::LabelCarriers::stored_only(label(
        1,
    )));
    let candidate = Some(crate::index::membership::LabelCarriers {
        label: label(1),
        implying: vec![label(2)],
    });
    let (operation, other) = (GenerationId::from_raw(7), GenerationId::from_raw(8));
    let key = ("Doc", "embedding");
    for (partitioned, taken) in [(false, 2), (true, 2), (false, 3), (true, 3)] {
        let what = format!("partitioned {partitioned}, taking {taken}");
        let reg = VectorIndexRegistry::new();
        follow_undeclared(&reg, 1, partitioned);
        reg.record_built(key.0, key.1, base.clone());
        let (_, revision) = reg.held_at(key.0, key.1).expect("recorded");
        let guard = reg
            .begin_change(
                key,
                revision,
                (base.clone(), candidate.clone()),
                Some(operation),
            )
            .expect("begun at its revision");
        for (id, vector) in [(5, [1.0, 0.0, 0.0]), (4, [-1.0, 0.0, 0.0])] {
            assert!(reg.mark(key, guard, id, Some(Scope::Gained)));
            assert_eq!(write(&reg, id, &vector), Ok(()), "{what}");
        }
        assert_eq!(reg.gained_dimension(key, operation), None, "not prepared");
        assert!(reg.finish_change(key, guard, Some(3)));
        assert_eq!(reg.gained_dimension(key, operation), Some(Some(3)));
        assert_eq!(reg.gained_dimension(key, other), None, "another's");

        reg.take_dimension(crate::index::IndexId::from_raw(1), taken);
        let following = reg
            .following(operation, &mut |_: &str| {
                Ok::<_, core::convert::Infallible>(Some((base.clone(), candidate.clone())))
            })
            .expect("the carriers are at hand");
        let kept = [4, 5].map(|id| reg.holds(key.0, key.1, NodeId::from_raw(id)));
        if taken == 3 {
            assert_eq!(following, Following::Prepared, "{what}");
            assert_eq!(reg.gained_dimension(key, operation), Some(Some(3)));
            assert_eq!(kept, [true, true], "{what}");
        } else {
            assert_eq!(
                following,
                Following::Refused(RefusedChange {
                    label: key.0.into(),
                    property: key.1.into(),
                    refused: AdmissionError {
                        id: 4,
                        error: VectorDomainError::DimensionMismatch { left: 3, right: 2 },
                    },
                }),
                "{what}"
            );
            assert_eq!(reg.gained_dimension(key, operation), None, "{what}");
            assert!(!reg.finish_change(key, guard, Some(3)), "refused for good");
            assert_eq!(kept, [false, false], "{what}");
            assert_eq!(write(&reg, 6, &[0.0, 1.0]), Ok(()), "{what}");
        }
        let health = reg.health_snapshot(key.0, key.1).expect("health");
        assert!(health.is_ready(), "{what}: {health:?}");
    }
}

/// The vectors of a change that did not come into force leave no dimension
/// behind them: once they are out, the index takes a first vector of any.
#[test]
fn a_withdrawn_change_leaves_no_dimension_behind() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_search::tantivy::Scope;
    let base = Some(crate::index::membership::LabelCarriers::stored_only(
        LabelId::new(1).expect("label id"),
    ));
    let key = ("Doc", "embedding");
    for partitioned in [false, true] {
        let reg = VectorIndexRegistry::new();
        follow_undeclared(&reg, 1, partitioned);
        reg.record_built(key.0, key.1, base.clone());
        let (_, revision) = reg.held_at(key.0, key.1).expect("recorded");
        let guard = reg
            .begin_change(key, revision, (base.clone(), None), None)
            .expect("begun at its revision");
        assert!(reg.mark(key, guard, 4, Some(Scope::Gained)));
        assert_eq!(write(&reg, 4, &[1.0, 0.0, 0.0]), Ok(()));
        assert!(reg.settle_change(key, guard, Scope::Gained, base.clone()));
        assert!(!reg.holds(key.0, key.1, NodeId::from_raw(4)));
        assert_eq!(
            write(&reg, 5, &[1.0, 0.0]),
            Ok(()),
            "partitioned {partitioned}"
        );
    }
}

/// A write of an unevaluable vector inserts nothing, through the single and
/// the partitioned index alike: a partitioned batch is checked whole before
/// any partition is written.
#[test]
fn a_refused_batch_changes_no_partition() {
    let single = VectorIndexRegistry::new();
    single.register(hnsw(1, "emb", "Doc", "embedding"));
    let sharded = VectorIndexRegistry::new();
    sharded.register_sharded(
        hnsw(1, "emb", "Doc", "embedding"),
        Arc::new(TwoPartitionRouter),
    );
    let batch = || {
        vec![
            (NodeId::from_raw(1), vec![-1.0, 0.0, 0.0]),
            (NodeId::from_raw(2), vec![1.0, 0.0, 0.0]),
            (NodeId::from_raw(3), vec![0.0, 0.0, 0.0]),
        ]
    };
    for reg in [&single, &sharded] {
        let refused = reg
            .on_vectors_written("Doc", "embedding", batch())
            .unwrap_err();
        assert_eq!(refused.id, 3);
        for q in [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]] {
            assert!(search(reg, "Doc", "embedding", &q, 5).unwrap().is_empty());
        }
    }
}

/// A search scores its hits exactly: the score of an exact match is exactly
/// zero cosine distance, and a vector past the f32 range of its dot product
/// still gets a finite score.
#[test]
fn search_scores_are_exact() {
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    reg.bulk_insert(
        "Doc",
        "embedding",
        [(1u64, vec![1e20, 1e20, 0.0]), (2, vec![0.0, 1.0, 0.0])].into_iter(),
    )
    .unwrap();
    let hits = search(&reg, "Doc", "embedding", &[1e20, 1e20, 0.0], 2).unwrap();
    assert_eq!(hits[0].id, 1);
    assert_eq!(hits[0].score, 0.0);
    assert!(hits[1].score.is_finite());
}

/// The ids the index answers `reader` with for the query nearest the moved
/// members, `None` when the store answers instead.
fn answered(reg: &VectorIndexRegistry, reader: Reader<'_>, k: usize) -> Option<Vec<u64>> {
    reg.search(
        ("Doc", "embedding"),
        reader,
        &[1.0, 0.0, 0.0],
        k,
        &mut coordinode_core::budget::Unmetered,
    )
    .expect("an evaluable query")
    .map(|hits| hits.into_iter().map(|h| h.id).collect())
}

/// What an index refused of a change is told to the certification proving
/// that change and to no other: not to a later one of the same carriers, nor
/// from a pass of a record that moved on, nor to a change moving other
/// labels, and it is gone once the change is settled. The first refusal
/// stands. Being prepared belongs to the certification the same way: what
/// the index kept for an earlier one of the same carriers does not answer for
/// a later one before the index has followed that. Before, it did, and a node
/// written between the two went unnoticed.
#[test]
fn a_refusal_belongs_to_the_certification_it_was_met_under() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_modality::GenerationId;
    use coordinode_search::tantivy::Scope;
    let id = |raw| LabelId::new(raw).expect("label id");
    let base = Some(crate::index::membership::LabelCarriers::stored_only(id(1)));
    let candidate = Some(crate::index::membership::LabelCarriers {
        label: id(1),
        implying: vec![id(2)],
    });
    let (earlier, later) = (GenerationId::from_raw(7), GenerationId::from_raw(8));
    let of_node = |id| AdmissionError {
        id,
        error: VectorDomainError::DimensionMismatch { left: 2, right: 3 },
    };
    let key = ("Doc", "embedding");
    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    reg.record_built("Doc", "embedding", base.clone());
    let begin = |operation| {
        let (_, revision) = reg.held_at("Doc", "embedding").expect("recorded");
        reg.begin_change(
            key,
            revision,
            (base.clone(), candidate.clone()),
            Some(operation),
        )
        .expect("begun at its revision")
    };

    // The certification `operation` as it moves the index's label.
    let following = |operation| {
        reg.following(operation, &mut |label: &str| {
            assert_eq!(label, "Doc");
            Ok::<_, core::convert::Infallible>(Some((base.clone(), candidate.clone())))
        })
        .expect("the carriers are at hand")
    };
    let unprepared = || Following::Unprepared(vec![("Doc".into(), "embedding".into())]);
    let refused = |id| {
        Following::Refused(RefusedChange {
            label: "Doc".into(),
            property: "embedding".into(),
            refused: of_node(id),
        })
    };

    assert_eq!(following(earlier), unprepared(), "not followed yet");
    let first = begin(earlier);
    assert_eq!(following(earlier), unprepared(), "being prepared");
    assert!(reg.finish_change(key, first, None));
    assert_eq!(following(earlier), Following::Prepared);
    assert_eq!(following(later), unprepared(), "prepared for another");
    assert!(reg.refuse_change(key, first, of_node(10)));
    assert!(reg.refuse_change(key, first, of_node(11)));
    assert_eq!(following(earlier), refused(10), "the first stands");
    assert_eq!(following(later), unprepared(), "it is not another's");
    let elsewhere = reg
        .following(earlier, &mut |_: &str| {
            Ok::<_, core::convert::Infallible>(None)
        })
        .expect("no carriers to read");
    assert_eq!(elsewhere, Following::Prepared, "a change of other labels");
    assert_eq!(
        reg.held("Doc", "embedding").expect("recorded").candidate,
        Some((candidate.clone(), false)),
        "no longer prepared"
    );

    // The same carriers proposed again.
    let second = begin(later);
    assert_eq!(following(earlier), unprepared(), "no longer followed");
    assert!(!reg.refuse_change(key, first, of_node(10)), "a late one");
    assert!(!reg.finish_change(key, first, None), "a late one");
    assert_eq!(following(later), unprepared(), "neither says anything");

    assert!(reg.refuse_change(key, second, of_node(12)));
    assert_eq!(following(later), refused(12));
    assert!(reg.settle_change(key, second, Scope::Gained, base.clone()));
    assert_eq!(following(later), unprepared(), "gone with the change");
    let (_, settled) = reg.held_at("Doc", "embedding").expect("recorded");
    assert!(
        !reg.refuse_change(key, settled, of_node(12)),
        "no change is left to refuse"
    );
}

/// While an index keeps the members of two interpretations of its label, a
/// reader is answered with its own alone, nearest first, the other's members
/// only leading the search on: the members only the candidate carries lie
/// nearest the query and are passed over for a reader under the facts in
/// force, and those only the facts in force carry for a reader under the
/// candidate. A reader holding neither is answered from the store. Once the
/// change is settled, the dropped members are gone from the graph and a
/// reader under the interpretation now in force is answered whole.
#[test]
fn a_reader_is_answered_with_its_own_interpretation_while_a_change_is_kept() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_search::tantivy::Scope;
    let id = |raw| LabelId::new(raw).expect("label id");
    let base = Some(crate::index::membership::LabelCarriers::stored_only(id(1)));
    let candidate = Some(crate::index::membership::LabelCarriers {
        label: id(1),
        implying: vec![id(2)],
    });
    let other = Some(crate::index::membership::LabelCarriers {
        label: id(1),
        implying: vec![id(3)],
    });

    let reg = VectorIndexRegistry::new();
    reg.register(hnsw(1, "emb", "Doc", "embedding"));
    // Shared members far from the query, then the candidate's own nearest,
    // then those of the facts in force next.
    let mut items: Vec<(u64, Vec<f32>)> = (0..60u64)
        .map(|i| (i, vec![0.0, 1.0, i as f32 * 0.01]))
        .collect();
    items.extend((100..110u64).map(|i| (i, vec![1.0, (i - 100) as f32 * 0.001, 0.0])));
    items.extend((200..205u64).map(|i| (i, vec![1.0, 0.05 + (i - 200) as f32 * 0.001, 0.0])));
    reg.bulk_insert("Doc", "embedding", items.into_iter())
        .unwrap();
    reg.record_built("Doc", "embedding", base.clone());
    let (_, revision) = reg.held_at("Doc", "embedding").expect("recorded");
    let guard = reg
        .begin_change(
            ("Doc", "embedding"),
            revision,
            (base.clone(), candidate.clone()),
            None,
        )
        .expect("begun at its revision");
    for gained in 100..110u64 {
        assert!(reg.mark(("Doc", "embedding"), guard, gained, Some(Scope::Gained)));
    }
    for retired in 200..205u64 {
        assert!(reg.mark(("Doc", "embedding"), guard, retired, Some(Scope::Retired)));
    }

    let as_base = answered(&reg, Reader::Of(base.as_ref()), 3).expect("the index answers");
    assert_eq!(
        as_base,
        [200, 201, 202],
        "the facts in force skip the gained"
    );
    // Before every member is written, a reader under the candidate answers
    // to the index's build policy, as during a build: admitted, it gets
    // what the graph holds, never a member only the facts in force carry.
    assert!(
        reg.preparing_for(("Doc", "embedding"), Reader::Of(candidate.as_ref())),
        "the candidate is being prepared"
    );
    assert!(!reg.preparing_for(("Doc", "embedding"), Reader::Of(base.as_ref())));
    let preparing = answered(&reg, Reader::Of(candidate.as_ref()), 12).expect("answered");
    assert!(
        preparing.iter().all(|id| !(200..205).contains(id)),
        "the candidate skips the retired while prepared: {preparing:?}"
    );
    assert!(reg.finish_change(("Doc", "embedding"), guard, None));
    assert!(!reg.preparing_for(("Doc", "embedding"), Reader::Of(candidate.as_ref())));
    let as_candidate = answered(&reg, Reader::Of(candidate.as_ref()), 12).expect("answered");
    assert_eq!(&as_candidate[..10], &(100..110).collect::<Vec<_>>()[..]);
    assert!(
        as_candidate.iter().all(|id| !(200..205).contains(id)),
        "the candidate skips the retired: {as_candidate:?}"
    );
    assert_eq!(answered(&reg, Reader::Of(other.as_ref()), 3), None);

    assert!(reg.settle_change(
        ("Doc", "embedding"),
        guard,
        Scope::Retired,
        candidate.clone()
    ));
    assert_eq!(
        reg.held("Doc", "embedding"),
        Some(crate::index::selection::Held::built(candidate.clone()))
    );
    let settled = answered(&reg, Reader::Of(candidate.as_ref()), 12).expect("answered");
    assert_eq!(&settled[..10], &(100..110).collect::<Vec<_>>()[..]);
    for retired in 200..205u64 {
        assert!(
            !reg.holds("Doc", "embedding", NodeId::from_raw(retired)),
            "retired member {retired} left the graph"
        );
    }
    assert_eq!(answered(&reg, Reader::Of(base.as_ref()), 3), None);
    assert!(
        !reg.mark(("Doc", "embedding"), guard, 1, None),
        "a pass of the settled change marks nothing"
    );
}
