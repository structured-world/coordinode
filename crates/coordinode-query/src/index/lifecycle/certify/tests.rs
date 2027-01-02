use super::*;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{IndexDescriptor, LocalSchemaStore, PartState};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};

fn test_engine(dir: &std::path::Path) -> StorageEngine {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    StorageEngine::open(&config).expect("open engine")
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

/// The label lookup keeps parts of two changes: one put in force earlier,
/// whose fold is about to drop its parts, and one being concluded now. The
/// fold commits after the conclusion has listed the definitions and before
/// it reads them. The conclusion's commit is refused as a write conflict,
/// and its retry, as the certification runs it, concludes the record the
/// fold left: the folded parts stay dropped and the concluded ones are in
/// force, nothing else.
#[test]
fn a_conclusion_never_brings_back_parts_a_fold_dropped() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = std::sync::Arc::new(test_engine(dir.path()));
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1)));
    let indexes = LocalIndexStore::new(&engine);
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    let mut lookup = indexes
        .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
        .expect("publish the lookup")
        .expect("a lookup");
    commit(&mut txn).expect("commit the lookup");
    let schemas = LocalSchemaStore::new(&engine);
    let (thing, gadget) = (
        schemas.bind_label("Thing").expect("bind"),
        schemas.bind_label("Gadget").expect("bind"),
    );
    let (folded, concluded) = (GenerationId::from_raw(1_000), GenerationId::from_raw(2_000));
    lookup.propose_parts(
        thing,
        folded,
        GenerationId::from_raw(1_001),
        GenerationId::from_raw(1_002),
    );
    lookup.conclude_parts(folded, PartState::InForce);
    lookup.propose_parts(
        gadget,
        concluded,
        GenerationId::from_raw(2_001),
        GenerationId::from_raw(2_002),
    );
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    indexes
        .put_definition_txn(&mut txn, &lookup)
        .expect("record the parts");
    commit(&mut txn).expect("commit the parts");

    // The fold of the first change, between the listing and the reads.
    let (fold_engine, fold_oracle) = (
        std::sync::Arc::clone(&engine),
        std::sync::Arc::clone(&oracle),
    );
    let id = lookup.id;
    *AFTER_LISTING.lock() = Some(Box::new(move || {
        let indexes = LocalIndexStore::new(&fold_engine);
        let mut def = indexes
            .load_definition(id)
            .expect("load")
            .expect("the lookup");
        def.drop_part(GenerationId::from_raw(1_001));
        def.drop_part(GenerationId::from_raw(1_002));
        let mut txn = Transaction::begin(&fold_engine, Some(&fold_oracle), fold_oracle.next());
        indexes.put_definition_txn(&mut txn, &def).expect("fold");
        commit(&mut txn).expect("commit the fold");
    }));

    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    stage_selection_conclusion(&engine, &mut txn, concluded, PartState::InForce, 1 << 20)
        .expect("stage the conclusion");
    assert!(AFTER_LISTING.lock().is_none(), "the fold ran in the window");
    assert!(
        matches!(commit(&mut txn), Err(CommitError::Conflict(_))),
        "the fold's commit after this one's snapshot refuses it"
    );
    // The retry, as the certification runs it.
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    stage_selection_conclusion(&engine, &mut txn, concluded, PartState::InForce, 1 << 20)
        .expect("stage the conclusion again");
    commit(&mut txn).expect("the retry commits");

    let def = indexes
        .load_definition(id)
        .expect("load")
        .expect("the lookup");
    let mut parts: Vec<(u64, PartState)> = def
        .selection
        .iter()
        .map(|p| (p.part.as_raw(), p.state))
        .collect();
    parts.sort_unstable_by_key(|(part, _)| *part);
    assert_eq!(
        parts,
        [(2_001, PartState::InForce), (2_002, PartState::InForce)],
        "exactly the concluded parts, in force"
    );
}

/// Counts the attempts of a conclusion, letting the fold take one more step
/// inside each of them when it would.
struct Race {
    attempts: std::sync::atomic::AtomicUsize,
    /// One message lets the fold go on after the step it stands at.
    go: std::sync::mpsc::Sender<()>,
    /// One message for each step the fold committed.
    stepped: parking_lot::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl Race {
    /// Run in the window of every attempt from the next one on.
    fn enter_each_attempt(self: std::sync::Arc<Self>) {
        *AFTER_LISTING.lock() = Some(Box::new(move || {
            self.attempts
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.go.send(()).expect("the fold stands or waits its turn");
            // A fold that gives way takes no step however long it is waited
            // for: the time only bounds a run that is right.
            let _stepped = self
                .stepped
                .lock()
                .recv_timeout(std::time::Duration::from_millis(300));
            self.enter_each_attempt();
        }));
    }
}

/// A change is concluded while the fold of an earlier one still has many
/// parts to drop from the same label lookup, each in a commit of its own that
/// lands within an attempt at the conclusion whenever the fold is free to
/// take it. The conclusion lands at its first attempt, and the fold then goes
/// on to its end.
/// Bug prevented: every step of the fold refused one more attempt, and over
/// enough parts the change ended as failed for a catalog that kept moving.
#[test]
fn a_conclusion_does_not_lose_to_every_step_of_a_fold() {
    use super::super::test_env::TestEnv;
    use std::time::{Duration, Instant};

    const FOLDED: u64 = 4;

    let env = TestEnv::open();
    let indexes = LocalIndexStore::new(&env.engine);
    let mut txn = env.begin();
    let mut lookup = indexes
        .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
        .expect("publish the lookup")
        .expect("a lookup");
    commit(&mut txn).expect("commit the lookup");
    drop(txn);
    let (earlier, concluded) = (GenerationId::from_raw(1_000), GenerationId::from_raw(2_000));
    for at in 0..FOLDED {
        lookup.propose_parts(
            env.label_id(&format!("Folded{at}")),
            earlier,
            GenerationId::from_raw(1_001 + 2 * at),
            GenerationId::from_raw(1_002 + 2 * at),
        );
    }
    lookup.conclude_parts(earlier, PartState::InForce);
    lookup.propose_parts(
        env.label_id("Probe"),
        concluded,
        GenerationId::from_raw(2_001),
        GenerationId::from_raw(2_002),
    );
    let mut txn = env.begin();
    indexes
        .put_definition_txn(&mut txn, &lookup)
        .expect("record the parts");
    indexes
        .put_certification_txn(
            &mut txn,
            &coordinode_modality::LabelCertificationRecord::accepted(
                concluded,
                vec!["Probe".to_string()],
            ),
            None,
        )
        .expect("accept the certification");
    commit(&mut txn).expect("commit the change");
    drop(txn);

    // The fold of the earlier change stands after its first step.
    let (go, goes) = std::sync::mpsc::channel::<()>();
    let (step, stepped) = std::sync::mpsc::channel::<()>();
    *super::super::AFTER_FOLD_STEP.lock() = Some(Box::new(move |_| {
        step.send(()).unwrap_or_default();
        goes.recv().unwrap_or_default();
        false
    }));
    // A part a commit: as over parts of a page of entries each.
    let builds = env.service_with(super::super::IndexBuildConfig {
        fold_page: 1,
        ..Default::default()
    });
    builds.shared.request_fold().expect("start the fold");
    stepped
        .recv_timeout(Duration::from_secs(20))
        .expect("the fold takes its first step");
    let race = std::sync::Arc::new(Race {
        attempts: std::sync::atomic::AtomicUsize::new(0),
        go,
        stepped: parking_lot::Mutex::new(stepped),
    });
    std::sync::Arc::clone(&race).enter_each_attempt();

    builds.submit_certification(concluded).expect("submit");
    let outcome = builds
        .wait(concluded, Some(Duration::from_secs(20)))
        .expect("wait");
    // No candidate is published for it, so it withdraws the parts.
    assert!(
        matches!(&outcome, Some(IndexBuildOutcome::Failed(BuildError::Other(why)))
            if why.contains("no longer published")),
        "{outcome:?}"
    );
    assert_eq!(
        race.attempts.load(std::sync::atomic::Ordering::Acquire),
        1,
        "attempts at the conclusion"
    );

    // With nobody to stand for, the fold drops every part left.
    *AFTER_LISTING.lock() = None;
    drop(race);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let left = indexes
            .load_definition(lookup.id)
            .expect("load")
            .expect("the lookup")
            .selection;
        if left.is_empty() {
            break;
        }
        assert!(Instant::now() < deadline, "left unfolded: {left:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    builds.shutdown();
}
