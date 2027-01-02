//! Which published changes of what types imply stand beside one another, over
//! a catalog of definitions alone: no node is stored and nothing certifies.

use super::*;
use coordinode_core::schema::definition::LabelCandidate;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{GenerationId, LabelCertificationRecord, PartState};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::transaction::{CommitContext, CommitError};

/// A catalog of types and what each implies.
struct Catalog {
    engine: StorageEngine,
    oracle: std::sync::Arc<TimestampOracle>,
    _dir: tempfile::TempDir,
}

/// The operation of the change another publication has under way.
const EARLIER: GenerationId = GenerationId::from_raw(1_000);

impl Catalog {
    /// Each type with what it implies, those implied first.
    fn of(types: &[(&str, &[&str])]) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1)));
        let engine =
            StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open the engine");
        let catalog = Self {
            engine,
            oracle,
            _dir: dir,
        };
        for (name, implies) in types {
            let mut schema = LabelSchema::new_node_id(*name);
            schema.set_implies(owned(implies));
            let mut txn = catalog.begin();
            LocalSchemaStore::new(&catalog.engine)
                .save_label_txn(&mut txn, &schema)
                .expect("define the type");
            commit(&mut txn).expect("commit the type");
        }
        catalog
    }

    fn begin(&self) -> Transaction<'_> {
        Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next())
    }

    fn schema(&self, name: &str) -> LabelSchema {
        LocalSchemaStore::new(&self.engine)
            .load_label(name)
            .expect("read the type")
            .expect("the type is declared")
    }

    /// Admit in `txn` that each of `changes` makes its type imply the labels
    /// given, as one publication, certified or in force at its commit.
    fn admit(
        &self,
        txn: &mut Transaction<'_>,
        changes: &[(&str, &[&str])],
        at_commit: bool,
    ) -> Result<ChangeScope, StoreError> {
        let own: Vec<LabelSchema> = changes
            .iter()
            .filter(|_| !at_commit)
            .map(|(name, _)| self.schema(name))
            .collect();
        let wanted: Vec<Vec<String>> = changes.iter().map(|(_, after)| owned(after)).collect();
        let changes: Vec<ImpliesChange<'_>> = changes
            .iter()
            .zip(&wanted)
            .map(|((name, _), after)| ImpliesChange {
                label: name,
                before: own
                    .iter()
                    .find(|s| s.name == *name)
                    .map_or(&[], |s| s.implies()),
                after,
                at_commit,
            })
            .collect();
        admit_changes_txn(&self.engine, txn, &changes, &|name| {
            own.iter().find(|s| s.name == name)
        })
    }

    /// Stage in `txn` the candidate that makes type `name` imply `after`.
    fn stage(&self, txn: &mut Transaction<'_>, name: &str, after: &[&str], by: GenerationId) {
        let mut schema = self.schema(name);
        schema.schema_revision += 1;
        schema.set_candidate(LabelCandidate {
            properties: schema.properties.clone(),
            mode: schema.mode,
            implies: Some(owned(after)),
            operation: by,
        });
        LocalSchemaStore::new(&self.engine)
            .publish_candidate_txn(txn, &schema)
            .expect("stage the candidate");
    }

    /// Publish, under [`EARLIER`], the change making `name` imply `after`.
    fn publish(&self, name: &str, after: &[&str]) {
        let mut txn = self.begin();
        self.stage(&mut txn, name, after, EARLIER);
        commit(&mut txn).expect("publish the earlier change");
    }

    /// The part a concluded change of the types `changed` left for `label`.
    fn part(&self, changed: &[&str], label: &str) -> SelectionPart {
        let mut txn = self.begin();
        LocalIndexStore::new(&self.engine)
            .put_certification_txn(
                &mut txn,
                &LabelCertificationRecord::accepted(EARLIER, owned(changed)),
                None,
            )
            .expect("record the operation");
        commit(&mut txn).expect("commit the record");
        SelectionPart {
            label: LocalSchemaStore::new(&self.engine)
                .label_id(label)
                .expect("read the label")
                .expect("the label is bound"),
            part: GenerationId::from_raw(1_001),
            operation: EARLIER,
            role: coordinode_modality::PartRole::Gained,
            state: PartState::InForce,
        }
    }
}

fn owned(labels: &[&str]) -> Vec<String> {
    labels.iter().map(ToString::to_string).collect()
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

/// The catalog the changes below meet in: what `device`, `asset` and the
/// types beside them imply.
fn devices<'a>(device: &'a [&'a str], asset: &'a [&'a str]) -> Catalog {
    Catalog::of(&[
        ("Root", &[]),
        ("Owner", &["Root"]),
        ("Asset", asset),
        ("Device", device),
        ("Task", &["Root"]),
        ("Errand", &["Root"]),
        ("Alpha", &[]),
        ("Beta", &[]),
    ])
}

/// A change is refused while one it shares a way with is being certified,
/// whichever of the two is above the other, whether either adds or removes
/// its implication, and also where the earlier moves no carrier because
/// another way leads to the same label. The refusal names the earlier type.
#[test]
fn a_change_sharing_a_way_with_an_undecided_one_is_refused() {
    type Change<'a> = (&'a str, &'a [&'a str]);
    let cases: [(&[&str], &[&str], Change, Change); 7] = [
        // The lower implication goes, the upper comes.
        (&["Asset"], &[], ("Device", &[]), ("Asset", &["Owner"])),
        (&["Asset"], &[], ("Asset", &["Owner"]), ("Device", &[])),
        // Both come, neither there before.
        (&[], &[], ("Device", &["Asset"]), ("Asset", &["Owner"])),
        (&[], &[], ("Asset", &["Owner"]), ("Device", &["Asset"])),
        // Both go.
        (&["Asset"], &["Owner"], ("Device", &[]), ("Asset", &[])),
        // A direct way beside the one through Asset: the earlier change moves
        // no carrier, and whether the later one does depends on it.
        (
            &["Asset", "Owner"],
            &["Owner"],
            ("Device", &["Asset"]),
            ("Asset", &[]),
        ),
        (
            &["Asset", "Owner"],
            &["Owner"],
            ("Asset", &[]),
            ("Device", &["Asset"]),
        ),
    ];
    for (device, asset, earlier, later) in cases {
        let catalog = devices(device, asset);
        catalog.publish(earlier.0, earlier.1);

        let refused = catalog.admit(&mut catalog.begin(), &[later], false);

        match refused {
            Err(StoreError::Invariant(why)) => assert!(
                why.contains(&format!("what :{} implies is still", earlier.0))
                    && why.contains(&format!("what :{} implies decides", later.0)),
                "{earlier:?}, {later:?}: {why}"
            ),
            other => panic!("{earlier:?}, {later:?}: admitted: {other:?}"),
        }
    }
}

/// A view a commit in flight holds back still shows a change that has ended
/// as being certified. It is not refused for that: the change prepared from
/// the view is judged by the parts the ended one left, and its commit by what
/// it read of the catalog, which is no longer the latest.
#[test]
fn a_change_ended_past_the_view_is_not_taken_for_an_undecided_one() {
    let catalog = devices(&[], &[]);
    catalog.publish("Device", &["Asset"]);
    let (_, in_flight) = catalog
        .engine
        .pending_commits()
        .admit_allocated(
            || catalog.oracle.next().as_raw(),
            Vec::new(),
            Vec::new(),
            None,
        )
        .expect("a commit in flight");
    let mut ended = catalog.schema("Device");
    assert!(ended.activate_candidate());
    ended.schema_revision += 1;
    let mut ending = catalog.begin();
    LocalSchemaStore::new(&catalog.engine)
        .save_label_txn(&mut ending, &ended)
        .expect("put it in force");
    commit(&mut ending).expect("the earlier change ends");

    let mut txn = catalog.begin();
    let viewed = LocalSchemaStore::new(&catalog.engine)
        .load_label_txn(&mut txn, "Device", None)
        .expect("read the type")
        .expect("declared");
    assert!(viewed.candidate().is_some(), "the view is not held back");
    catalog
        .admit(&mut txn, &[("Asset", &["Owner"])], false)
        .expect("nothing undecided is left");
    catalog.stage(&mut txn, "Asset", &["Owner"], GenerationId::from_raw(2_000));
    let refused = commit(&mut txn);
    assert!(
        matches!(
            refused,
            Err(CommitError::Conflict(_)
                | CommitError::RevisionMismatch { .. }
                | CommitError::InvariantRefused { .. })
        ),
        "{refused:?}"
    );

    drop(in_flight);
    catalog
        .admit(&mut catalog.begin(), &[("Asset", &["Owner"])], false)
        .expect("a view past its end");
}

/// Changes no type and label tie together stand side by side: two types with
/// one unchanged label above both, and a change above a type another one
/// leaves on every way it had.
#[test]
fn changes_sharing_no_way_are_admitted_side_by_side() {
    let catalog = devices(&["Alpha"], &[]);
    catalog.publish("Task", &["Root", "Alpha"]);
    for later in [
        ("Errand", ["Root", "Beta"].as_slice()),
        ("Asset", &["Owner"]),
        // Below Alpha as Task comes to be, on another way altogether.
        ("Device", &["Alpha", "Beta"]),
    ] {
        catalog
            .admit(&mut catalog.begin(), &[later], false)
            .unwrap_or_else(|e| panic!("{later:?}: {e}"));
    }
}

/// The changes of one publication take effect together and are judged so: a
/// way both of them have a part in refuses neither. One of another
/// publication on that way refuses them.
#[test]
fn the_changes_of_one_publication_do_not_overlap_each_other() {
    let both: [(&str, &[&str]); 2] = [("Device", &["Asset"]), ("Asset", &["Owner"])];
    let catalog = devices(&[], &[]);
    let mut txn = catalog.begin();
    catalog.admit(&mut txn, &both, false).expect("one change");
    let later = GenerationId::from_raw(2_000);
    for (name, after) in both {
        catalog.stage(&mut txn, name, after, later);
    }
    commit(&mut txn).expect("its own records do not stand in its way");

    let catalog = devices(&[], &[]);
    catalog.publish("Owner", &[]);
    let refused = catalog.admit(&mut catalog.begin(), &both, false);
    assert!(
        matches!(&refused, Err(StoreError::Invariant(why)) if why.contains(":Owner implies")),
        "{refused:?}"
    );
}

/// Of two overlapping changes prepared from one view, where neither shows in
/// what the other read, the second to commit is refused as a conflict, in
/// either order; and so where the upper type was implied by nothing in that
/// view. Made again from a view with the first, it is refused by name.
#[test]
fn overlapping_changes_of_one_view_do_not_both_commit() {
    for device in [&["Asset"] as &[&str], &[]] {
        // The implication that is there goes, the one that is not comes.
        let lower: &[&str] = if device.is_empty() { &["Asset"] } else { &[] };
        let pair: [(&str, &[&str]); 2] = [("Device", lower), ("Asset", &["Owner"])];
        for order in [[0, 1], [1, 0]] {
            let [first, second] = order.map(|i| pair[i]);
            let catalog = devices(device, &[]);
            let view = catalog.oracle.next();
            let mut txns =
                [(); 2].map(|()| Transaction::begin(&catalog.engine, Some(&catalog.oracle), view));
            for (txn, (change, by)) in txns.iter_mut().zip([(first, 1_000), (second, 2_000)]) {
                catalog
                    .admit(txn, &[change], false)
                    .expect("nothing in the way in its view");
                catalog.stage(txn, change.0, change.1, GenerationId::from_raw(by));
            }
            let [mut one, mut other] = txns;

            commit(&mut one).expect("the first commits");
            let refused = commit(&mut other);

            assert!(
                matches!(
                    refused,
                    Err(CommitError::Conflict(_)
                        | CommitError::RevisionMismatch { .. }
                        | CommitError::InvariantRefused { .. })
                ),
                "{second:?} beside {first:?}: {refused:?}"
            );
            let again = catalog.admit(&mut catalog.begin(), &[second], false);
            assert!(
                matches!(&again, Err(StoreError::Invariant(why))
                    if why.contains(&format!("what :{} implies is still", first.0))),
                "{second:?} after {first:?}: {again:?}"
            );
        }
    }
}

/// Two changes prepared from one view that share an unchanged label alone
/// both commit at the first attempt.
#[test]
fn independent_changes_of_one_view_both_commit() {
    let catalog = devices(&[], &[]);
    let view = catalog.oracle.next();
    let mut txns =
        [(); 2].map(|()| Transaction::begin(&catalog.engine, Some(&catalog.oracle), view));
    let changes: [(&str, &[&str]); 2] =
        [("Task", &["Root", "Alpha"]), ("Errand", &["Root", "Beta"])];
    for (at, (txn, change)) in txns.iter_mut().zip(changes).enumerate() {
        catalog.admit(txn, &[change], false).expect("independent");
        let by = GenerationId::from_raw(1_000 * (at as u64 + 1));
        catalog.stage(txn, change.0, change.1, by);
    }
    for (txn, change) in txns.iter_mut().zip(changes) {
        commit(txn).unwrap_or_else(|e| panic!("{change:?}: {e}"));
    }
}

/// A type declared for the first time is refused what it implies while a
/// change deciding whether some type implies it is being certified, and by
/// no other: one of a label above it was laid out for whoever writes its
/// nodes.
#[test]
fn a_first_declaration_is_refused_by_an_undecided_change_below_it_alone() {
    // Device is to imply Fresh, a name nothing declares.
    let catalog = devices(&[], &[]);
    catalog.publish("Device", &["Fresh"]);
    let refused = catalog.admit(&mut catalog.begin(), &[("Fresh", &["Owner"])], true);
    assert!(
        matches!(&refused, Err(StoreError::Invariant(why)) if why.contains(":Device implies")),
        "{refused:?}"
    );

    let catalog = devices(&["Fresh"], &[]);
    catalog.publish("Asset", &["Owner"]);
    catalog
        .admit(&mut catalog.begin(), &[("Fresh", &["Asset"])], true)
        .expect("a change above it is not in the way");
    // Device implies Fresh whatever becomes of its change.
    let catalog = devices(&["Fresh"], &[]);
    catalog.publish("Device", &["Fresh", "Alpha"]);
    catalog
        .admit(&mut catalog.begin(), &[("Fresh", &["Owner"])], true)
        .expect("a change of the same type deciding another label is not in the way");
}

/// The parts of a concluded change are waited for by a change that shares a
/// way with it and by no other, found from the types it changed and the
/// label its part is for.
#[test]
fn a_concluded_change_is_waited_for_by_those_sharing_a_way_with_it() {
    // Device stopped implying Asset: the way is gone from the catalog, and
    // the part for Asset tells of it.
    let catalog = devices(&[], &[]);
    let part = catalog.part(&["Device"], "Asset");
    let beside = |changes: &[(&str, &[&str])]| {
        let mut txn = catalog.begin();
        let scope = catalog.admit(&mut txn, changes, false).expect("admitted");
        scope.admit_beside(&catalog.engine, &mut txn, &part)
    };
    match beside(&[("Asset", &["Owner"])]) {
        Err(StoreError::PartsNotFolded { label, name }) => {
            assert_eq!((label, name.as_str()), (part.label, "Asset"));
        }
        other => panic!("not waited for: {other:?}"),
    }
    beside(&[("Task", &["Root", "Alpha"])]).expect("nothing in common");
    beside(&[]).expect("a publication changing no implication");

    // Asset came to imply Owner, and Device is to imply Asset.
    let catalog = devices(&[], &["Owner"]);
    let part = catalog.part(&["Asset"], "Owner");
    let mut txn = catalog.begin();
    let scope = catalog
        .admit(&mut txn, &[("Device", &["Asset"])], false)
        .expect("admitted");
    let refused = scope.admit_beside(&catalog.engine, &mut txn, &part);
    assert!(
        matches!(&refused, Err(StoreError::PartsNotFolded { name, .. }) if name == "Owner"),
        "{refused:?}"
    );
}

/// A part whose operation left no record is judged by its label alone, and
/// one for a label without an identity is damage named as such.
#[test]
fn a_part_without_its_operation_is_judged_by_its_label() {
    let catalog = devices(&[], &[]);
    let mut part = catalog.part(&["Device"], "Owner");
    part.operation = GenerationId::from_raw(9_000);
    let mut txn = catalog.begin();
    let scope = catalog
        .admit(&mut txn, &[("Asset", &["Owner"])], false)
        .expect("admitted");
    let refused = scope.admit_beside(&catalog.engine, &mut txn, &part);
    assert!(
        matches!(refused, Err(StoreError::PartsNotFolded { .. })),
        "{refused:?}"
    );

    part.label = coordinode_core::schema::label_id::LabelId::new(4_000).expect("not zero");
    let damaged = scope.admit_beside(&catalog.engine, &mut txn, &part);
    assert!(
        matches!(&damaged, Err(StoreError::Invariant(why)) if why.contains("no identity record")),
        "{damaged:?}"
    );
}

/// What the admission reads is charged to the transaction's budget: one too
/// small for it refuses the change.
#[test]
fn the_admission_is_held_to_the_budget_of_its_transaction() {
    let catalog = devices(&["Asset"], &[]);
    let mut txn = catalog.begin();
    txn.charge_writes_to(Some(std::sync::Arc::new(QueryBudget::new(64))));
    let refused = catalog.admit(&mut txn, &[("Asset", &["Owner"])], false);
    assert!(matches!(refused, Err(StoreError::Budget(_))), "{refused:?}");
}
