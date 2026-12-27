use std::sync::atomic::Ordering;

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::graph::types::{Value, VectorMetric};
use coordinode_core::schema::definition::LabelSchema;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};

use super::*;
use crate::index::dimension::publish_with_survey_txn;
use crate::index::lifecycle::REFUSE_EXECUTORS;
use crate::index::lifecycle::test_env::{Fault, TestEnv, commit};
use crate::index::vector_build::{BEFORE_HAND_OVER, BEFORE_SCAN};
use crate::index::vector_registry::CatalogDimension;
use crate::index::{IndexDescriptor, VectorIndexConfig};

fn env() -> Arc<TestEnv> {
    let env = TestEnv::open_with_vectors();
    let mut fields = FieldInterner::new();
    for name in ["Doc", "emb"] {
        fields.intern(name);
    }
    env.set_fields(&fields);
    env
}

/// A vector index on `:Doc(emb)` that declares no dimension.
fn undeclared(metric: VectorMetric) -> IndexDescriptor {
    let config = VectorIndexConfig {
        dimensions: 0,
        metric,
        ..VectorIndexConfig::default()
    };
    IndexDescriptor::hnsw("doc_emb", "Doc", "emb", config)
}

/// What these tests do with a member: write nodes with a vector, create an
/// index over them, and read back what the catalog and the member know of it.
trait Docs {
    fn put_vector(&self, label: &str, id: u64, vector: &[f32]);
    fn create(&self, metric: VectorMetric) -> IndexDefinition;
    fn known(&self) -> &VectorIndexRegistry;
    fn stored(&self, def: &IndexDefinition) -> Option<IndexDefinition>;
    fn state(&self, def: &IndexDefinition) -> Option<BuildState>;
    fn bound(&self, def: &IndexDefinition) -> Option<u32>;
}

impl Docs for TestEnv {
    fn put_vector(&self, label: &str, id: u64, vector: &[f32]) {
        let mut record = NodeRecord::new(self.label_id(label));
        let field = self.fields_now().lookup("emb").expect("emb field");
        record.set(field, Value::Vector(vector.to_vec()));
        let mut txn = self.begin();
        LocalNodeStore
            .put(&mut txn, 1, NodeId::from_raw(id), &record)
            .expect("put");
        commit(&mut txn).expect("commit node");
    }

    /// Publish the index with its build admitted, as CREATE VECTOR INDEX does.
    fn create(&self, metric: VectorMetric) -> IndexDefinition {
        self.label_id("Doc");
        let mut txn = self.begin();
        let def =
            publish_with_survey_txn(&self.engine, &mut txn, undeclared(metric)).expect("publish");
        commit(&mut txn).expect("commit publication");
        def
    }

    fn known(&self) -> &VectorIndexRegistry {
        self.vectors.as_ref().expect("keeps vector indexes")
    }

    fn stored(&self, def: &IndexDefinition) -> Option<IndexDefinition> {
        LocalIndexStore::new(&self.engine)
            .load_definition(def.id)
            .expect("load definition")
    }

    fn state(&self, def: &IndexDefinition) -> Option<BuildState> {
        LocalIndexStore::new(&self.engine)
            .load_build(def.generation)
            .expect("load build")
            .map(|(record, _)| record.state)
    }

    fn bound(&self, def: &IndexDefinition) -> Option<u32> {
        LocalIndexStore::new(&self.engine)
            .bound_dimension(def.id)
            .expect("read the dimension")
    }
}

/// Run the build of `def` to the end of its executor.
fn build(builds: &IndexBuildService, def: &IndexDefinition) -> Option<IndexBuildOutcome> {
    let left = builds.submit_vector(def, None).expect("submit");
    assert!(left.is_none(), "no claim was handed over");
    builds.wait_here(def.generation)
}

/// The build of an index over stored vectors of one dimension fixes it with
/// its publication, in the catalog and for this member; over none it is
/// published as well and stays free, and says so by the same means.
#[test]
fn a_survey_publishes_the_index_with_the_dimension_its_vectors_have() {
    for (vectors, taken) in [(0, None), (2, Some(2))] {
        let env = env();
        for id in 1..=vectors {
            env.put_vector("Doc", id, &[1.0, id as f32]);
        }
        // Another label's vectors say nothing of the index.
        env.put_vector("Other", 9, &[1.0, 0.0, 0.0]);
        let def = env.create(VectorMetric::L2);
        let builds = env.service(1);

        let outcome = build(&builds, &def);

        assert!(
            matches!(outcome, Some(IndexBuildOutcome::Published { .. })),
            "{outcome:?}"
        );
        assert_eq!(env.state(&def), Some(BuildState::Published));
        assert_eq!(env.bound(&def), taken);
        let known = match taken {
            Some(dimension) => CatalogDimension::Bound(dimension as usize),
            None => CatalogDimension::Open,
        };
        assert_eq!(env.known().dimension_of(def.id), Some(known));
        assert_eq!(
            env.stored(&def).as_ref(),
            Some(&def),
            "the definition is written once"
        );
        for id in 1..=vectors {
            assert!(env.known().holds("Doc", "emb", NodeId::from_raw(id)));
        }
        assert!(!env.known().holds("Doc", "emb", NodeId::from_raw(9)));
        let health = env.known().health_snapshot("Doc", "emb").expect("health");
        assert!(health.is_ready(), "{health:?}");
    }
}

/// An index over stored vectors of two dimensions can hold neither for good:
/// its creation fails with both named, and the index is gone with no
/// dimension left behind, its name free.
#[test]
fn a_survey_of_differing_vectors_withdraws_the_index() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    env.put_vector("Doc", 2, &[1.0, 0.0, 0.0]);
    let def = env.create(VectorMetric::L2);

    build(&env.service(1), &def);

    let Some(BuildState::Failed { reason, .. }) = env.state(&def) else {
        panic!("{:?}", env.state(&def));
    };
    assert!(
        reason.contains("more than one dimension") && reason.contains("3 and 2"),
        "{reason}"
    );
    assert_eq!(env.stored(&def), None);
    assert_eq!(env.bound(&def), None);
    assert!(!env.known().has_index("Doc", "emb"));
    assert_eq!(env.known().dimension_of(def.id), None);
    let again = env.create(VectorMetric::L2);
    assert_ne!(again.id, def.id);
}

/// A stored vector the graph cannot rank (zero under cosine) fails the graph
/// of this member and nothing else: the vectors have one dimension, so the
/// index is published with it, while searches are told why there is no graph.
#[test]
fn a_vector_no_graph_ranks_fails_the_graph_and_not_the_index() {
    let env = env();
    env.put_vector("Doc", 1, &[0.0, 0.0]);
    env.put_vector("Doc", 2, &[1.0, 0.0]);
    let def = env.create(VectorMetric::Cosine);

    build(&env.service(1), &def);

    assert_eq!(env.state(&def), Some(BuildState::Published));
    assert_eq!(env.bound(&def), Some(2));
    assert!(env.stored(&def).is_some());
    let health = env.known().health_snapshot("Doc", "emb").expect("health");
    assert!(
        matches!(
            health,
            coordinode_vector::health::IndexHealthState::Offline { .. }
        ),
        "{health:?}"
    );
}

/// A member that does not lead fills its graph and leaves the outcome to the
/// one that does: it records nothing, takes no dimension on its own word, and
/// refuses no commit either.
#[test]
fn a_member_that_cannot_record_the_outcome_only_fills_its_graph() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let claim = env.known().register_for_build(def.clone(), None);
    assert!(claim.is_some());
    env.inject(Some(Fault::NotLeader));
    let builds = env.service(1);

    let left = builds.submit_vector(&def, claim).expect("submit");
    assert!(left.is_none(), "the executor has the claim");
    builds.wait_here(def.generation);

    assert_eq!(env.state(&def), Some(BuildState::Accepted));
    assert_eq!(env.bound(&def), None);
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Open)
    );
    assert!(env.known().holds("Doc", "emb", NodeId::from_raw(1)));
}

/// An executor that fails with its record not ended says so to the commits
/// waiting for it: nothing else would end their wait. The build is still
/// there, and the next attempt ends it.
#[test]
fn a_survey_that_could_not_be_recorded_is_told_and_taken_up_again() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let builds = env.service(1);
    let seen = env.known().held_changes().seen();
    env.inject(Some(Fault::CatalogRefuses));

    build(&builds, &def);

    assert_eq!(env.state(&def), Some(BuildState::Accepted));
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Unended)
    );
    assert_ne!(env.known().held_changes().seen(), seen, "nobody was woken");
    // The registration that follows, as a member makes it, does not begin
    // another survey: a commit waiting for one would never be woken.
    env.known().follow_dimension(&def);
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Unended)
    );

    env.inject(None);
    build(&builds, &def);
    assert_eq!(env.state(&def), Some(BuildState::Published));
    assert_eq!(env.bound(&def), Some(2));
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Bound(2))
    );
}

/// A build the catalog does not let this member take tells the commits
/// waiting for it before the graph is filled, not after: they do not wait for
/// the graph, which this member fills all the same.
#[test]
fn a_build_that_cannot_be_taken_is_told_before_its_graph_is_filled() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    env.known().follow_dimension(&def);
    let claim = env.known().register_for_build(def.clone(), None);
    assert!(claim.is_some());
    env.inject(Some(Fault::CatalogRefuses));
    let (member, index) = (Arc::clone(&env), def.id);
    let (told, tells) = std::sync::mpsc::channel();
    *BEFORE_SCAN.lock() = Some(Box::new(move |_| {
        told.send(member.known().dimension_of(index))
            .expect("the test waits for it");
    }));
    let builds = env.service(1);

    let left = builds.submit_vector(&def, claim).expect("submit");
    assert!(left.is_none(), "the executor has the claim");
    builds.wait_here(def.generation);

    assert_eq!(
        tells.try_recv().expect("the graph was filled"),
        Some(CatalogDimension::Unended)
    );
    assert_eq!(env.state(&def), Some(BuildState::Accepted));
    assert!(env.known().holds("Doc", "emb", NodeId::from_raw(1)));
    let health = env.known().health_snapshot("Doc", "emb").expect("health");
    assert!(health.is_ready(), "{health:?}");
}

/// An outcome the catalog refuses fails the build, and the failure the catalog
/// does take is recorded with the index withdrawn at once, while the executor
/// still owns the graph: nothing fills a graph for an index that is gone, and
/// the withdrawal of it here does not wait for the executor's own claim.
#[test]
fn a_refused_outcome_withdraws_the_index_before_its_graph_goes_on() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    env.known().follow_dimension(&def);
    let claim = env.known().register_for_build(def.clone(), None);
    assert!(claim.is_some());
    // Taken by then: the next move is the outcome.
    let member = Arc::clone(&env);
    *BEFORE_SCAN.lock() = Some(Box::new(move |_| {
        member.inject(Some(Fault::CatalogRefusesOnce));
    }));
    let (member, built) = (Arc::clone(&env), def.clone());
    let (told, tells) = std::sync::mpsc::channel();
    *BEFORE_HAND_OVER.lock() = Some(Box::new(move |_| {
        told.send((member.state(&built), member.stored(&built)))
            .expect("the test waits for it");
    }));
    let builds = env.service(1);

    let left = builds.submit_vector(&def, claim).expect("submit");
    assert!(left.is_none(), "the executor has the claim");
    let outcome = builds.wait_here(def.generation);

    let (state, stored) = tells.try_recv().expect("the scan was through");
    assert!(
        matches!(state, Some(BuildState::Failed { .. })),
        "{state:?}"
    );
    assert_eq!(stored, None);
    let Some(IndexBuildOutcome::Failed(error)) = outcome else {
        panic!("{outcome:?}");
    };
    assert!(
        error.to_string().contains("the catalog takes nothing"),
        "{error}"
    );
    assert_eq!(env.bound(&def), None);
    assert!(!env.known().has_index("Doc", "emb"));
    assert_eq!(env.known().dimension_of(def.id), None);
}

/// A build left by an earlier process whose index cannot be read as it is
/// taken up is refused to whoever takes the work up, who tries again: no
/// executor ends without the outcome, which would leave the record with
/// nobody to end it. The index is registered here only after the refusal, and
/// the next attempt ends the build for the commits waiting for it.
#[test]
fn a_build_whose_index_cannot_be_read_is_left_to_the_next_attempt() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let builds = env.service(1);

    INDEX_READS_FAILING.store(1, Ordering::SeqCst);
    let refused = builds.resume();

    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("the catalog is unavailable")),
        "{refused:?}"
    );
    assert!(
        builds.wait_here(def.generation).is_none(),
        "an executor took a build of an index nobody read"
    );
    assert_eq!(env.state(&def), Some(BuildState::Accepted));
    env.known().follow_dimension(&def);
    let claim = env.known().register_for_build(def.clone(), None);
    assert!(claim.is_some());
    drop(claim);
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Open)
    );
    let seen = env.known().held_changes().seen();

    assert_eq!(builds.resume().expect("resume again"), [def.generation]);
    builds.wait_here(def.generation);

    assert_eq!(env.state(&def), Some(BuildState::Published));
    assert_eq!(env.bound(&def), Some(2));
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Bound(2))
    );
    assert_ne!(env.known().held_changes().seen(), seen, "nobody was woken");
}

/// What a survey still reading for an earlier generation of an index meets
/// says nothing of the later one: a commit is not let through by it.
#[test]
fn a_vector_met_for_an_earlier_generation_says_nothing_of_the_later_one() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let member = Arc::clone(&env);
    let mut later = def.clone();
    *BEFORE_SCAN.lock() = Some(Box::new(move |_| {
        let store = LocalIndexStore::new(&member.engine);
        let mut txn = member.begin();
        later.generation = store
            .allocate_generation_txn(&mut txn)
            .expect("a later generation");
        store.put_definition_txn(&mut txn, &later).expect("move on");
        commit(&mut txn).expect("commit the later generation");
        member.known().follow_dimension(&later);
    }));

    build(&env.service(1), &def);

    assert!(BEFORE_SCAN.lock().is_none(), "the reading was met");
    assert_ne!(
        env.stored(&def).expect("the index stands").generation,
        def.generation
    );
    assert_eq!(env.bound(&def), None);
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Open)
    );
}

/// A build whose executor could not be started is cancelled, which withdraws
/// the index it was creating; where the catalog does not take that either,
/// the commits waiting for it are told.
#[test]
fn a_build_whose_executor_cannot_start_leaves_nobody_waiting() {
    for recorded in [true, false] {
        let env = env();
        env.put_vector("Doc", 1, &[1.0, 0.0]);
        let def = env.create(VectorMetric::L2);
        env.known().follow_dimension(&def);
        let claim = env.known().register_for_build(def.clone(), None);
        let builds = env.service(1);
        if !recorded {
            env.inject(Some(Fault::CatalogRefuses));
        }

        REFUSE_EXECUTORS.store(true, Ordering::SeqCst);
        let refused = builds.submit_vector(&def, claim);
        REFUSE_EXECUTORS.store(false, Ordering::SeqCst);

        assert!(refused.is_err());
        assert!(
            !env.known().is_building(def.generation),
            "the claim is let go"
        );
        if recorded {
            assert_eq!(env.state(&def), Some(BuildState::Cancelled));
            assert_eq!(env.stored(&def), None);
            assert_eq!(env.known().dimension_of(def.id), None);
        } else {
            assert_eq!(env.state(&def), Some(BuildState::Accepted));
            assert_eq!(
                env.known().dimension_of(def.id),
                Some(CatalogDimension::Unended)
            );
        }
        assert_eq!(env.bound(&def), None);
    }
}

/// Nodes that come to carry the label while the vectors are read are read
/// too: a type implying it by then, its own vectors stored before. The
/// outcome is of the nodes the index covers when it lands, not of those it
/// covered when the reading began.
#[test]
fn carriers_that_move_during_a_survey_are_read_before_it_concludes() {
    let env = env();
    env.put_vector("Task", 1, &[1.0, 0.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let member = Arc::clone(&env);
    *BEFORE_SCAN.lock() = Some(Box::new(move |_| {
        let mut task = LabelSchema::new_node_id("Task");
        task.set_implies(vec!["Doc".to_string()]);
        task.schema_revision = 1;
        LocalSchemaStore::new(&member.engine)
            .save_label(&task)
            .expect("Task comes to imply Doc");
    }));

    build(&env.service(1), &def);

    assert!(BEFORE_SCAN.lock().is_none(), "the reading was met");
    assert_eq!(env.state(&def), Some(BuildState::Published));
    assert_eq!(env.bound(&def), Some(3));
    assert_eq!(
        env.known().dimension_of(def.id),
        Some(CatalogDimension::Bound(3))
    );
}

/// An index dropped while its vectors are read stays dropped: the executor
/// leaves no record, no dimension and no registration behind.
#[test]
fn an_index_dropped_during_its_survey_leaves_nothing() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    let def = env.create(VectorMetric::L2);
    let (member, dropped) = (Arc::clone(&env), def.clone());
    *BEFORE_SCAN.lock() = Some(Box::new(move |_| {
        let mut txn = member.begin();
        LocalIndexStore::new(&member.engine)
            .delete_definition_txn(&mut txn, &dropped)
            .expect("drop");
        commit(&mut txn).expect("commit the drop");
    }));

    build(&env.service(1), &def);

    assert_eq!(env.stored(&def), None);
    assert_eq!(env.state(&def), None);
    assert_eq!(env.bound(&def), None);
    assert!(!env.known().has_index("Doc", "emb"));
    assert_eq!(env.known().dimension_of(def.id), None);
}

/// Taking the work up again records a build for an index that has none and
/// no dimension, and only for it. Such an index stands already: over vectors
/// that differ it is kept, failed, not withdrawn.
#[test]
fn an_index_without_a_record_of_its_survey_is_surveyed_when_work_resumes() {
    for differing in [false, true] {
        let env = env();
        env.put_vector("Doc", 1, &[1.0, 0.0]);
        if differing {
            env.put_vector("Doc", 2, &[1.0, 0.0, 0.0]);
        }
        let mut txn = env.begin();
        let def = LocalIndexStore::new(&env.engine)
            .publish_definition_txn(&mut txn, undeclared(VectorMetric::L2))
            .expect("publish");
        commit(&mut txn).expect("commit publication");
        let builds = env.service(1);

        assert_eq!(builds.resume().expect("resume"), [def.generation]);
        builds.wait_here(def.generation);

        let kept = env.stored(&def).expect("the index is kept");
        if differing {
            assert!(matches!(kept.state, IndexState::Failed { .. }));
            assert!(matches!(env.state(&def), Some(BuildState::Failed { .. })));
            assert_eq!(env.bound(&def), None);
        } else {
            assert_eq!(kept, def);
            assert_eq!(env.state(&def), Some(BuildState::Published));
            assert_eq!(env.bound(&def), Some(2));
        }
        assert_eq!(builds.resume().expect("resume again"), []);
    }
}

/// Store at node `id` a body no node record decodes from.
// A record no store would write is written past the stores.
#[allow(clippy::disallowed_types)]
fn damage(env: &TestEnv, id: u64) {
    env.engine
        .put(
            coordinode_storage::engine::partition::Partition::Node,
            &coordinode_core::graph::node::encode_node_key(1, NodeId::from_raw(id)),
            &[0xff, 0x00],
        )
        .expect("damage");
}

/// A survey that cannot read one of the stored nodes proves no dimension: the
/// build fails with the node named, and nothing is fixed by those it did read.
#[test]
fn a_node_that_does_not_decode_leaves_the_dimension_unproved() {
    let env = env();
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    damage(&env, 2);
    let def = env.create(VectorMetric::L2);
    let builds = env.service(1);

    let outcome = build(&builds, &def);

    let Some(IndexBuildOutcome::Failed(error)) = &outcome else {
        panic!("{outcome:?}");
    };
    assert!(error.to_string().contains("node 2"), "{error}");
    assert_eq!(env.bound(&def), None);
}

/// So does the pass over the vectors a restore loaded: it ends with the error
/// and settles no index by a part of them.
#[test]
fn a_loaded_node_that_does_not_decode_settles_no_index() {
    let env = env();
    let def = env.create(VectorMetric::L2);
    let builds = env.service(1);
    build(&builds, &def);
    env.put_vector("Doc", 1, &[1.0, 0.0]);
    damage(&env, 2);

    let refused = builds.survey_restored_vectors().expect_err("not all read");

    assert!(refused.contains("node 2"), "{refused}");
    assert_eq!(env.bound(&def), None);
    assert_eq!(env.stored(&def).expect("kept").state, def.state);
}

/// Vectors a restore loads for an index already published over none fix its
/// dimension, and over ones that differ the index is kept, failed, until a
/// load that fits. The operation that created the index keeps its outcome
/// through all of it.
#[test]
fn loaded_vectors_settle_an_index_without_reopening_its_creation() {
    let env = env();
    let def = env.create(VectorMetric::L2);
    let builds = env.service(1);
    build(&builds, &def);
    assert_eq!(env.state(&def), Some(BuildState::Published));

    env.put_vector("Doc", 1, &[1.0, 0.0]);
    env.put_vector("Doc", 2, &[1.0, 0.0, 0.0]);
    builds.survey_restored_vectors().expect("survey");
    let kept = env.stored(&def).expect("the index is kept");
    let IndexState::Failed { reason } = &kept.state else {
        panic!("{:?}", kept.state);
    };
    assert!(reason.contains("3 and 2"), "{reason}");
    assert_eq!(env.bound(&def), None);
    assert_eq!(env.state(&def), Some(BuildState::Published));

    env.put_vector("Doc", 2, &[0.0, 1.0]);
    builds.survey_restored_vectors().expect("survey");
    assert_eq!(env.stored(&def).expect("kept").state, IndexState::Ready);
    assert_eq!(env.bound(&def), Some(2));
    assert_eq!(env.state(&def), Some(BuildState::Published));

    // Taken for good: what is loaded later does not move it.
    env.put_vector("Doc", 1, &[1.0, 0.0, 0.0]);
    env.put_vector("Doc", 2, &[1.0, 0.0, 0.0]);
    builds.survey_restored_vectors().expect("survey");
    assert_eq!(env.bound(&def), Some(2));
}
