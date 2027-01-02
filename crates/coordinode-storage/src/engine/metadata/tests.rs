//! Metadata commands decided at ordered application.

use std::sync::Arc;

use coordinode_core::graph::intern::{DictionaryError, field_id_key, field_name_key};
use coordinode_core::txn::proposal::{MetadataCommand, Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use tempfile::TempDir;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};

fn durable_cfg(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn open(dir: &TempDir) -> (StorageEngine, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&durable_cfg(dir), oracle.clone()).unwrap();
    (engine, oracle)
}

fn register(names: &[&str]) -> Mutation {
    Mutation::Command(MetadataCommand::RegisterFields {
        names: names.iter().map(|n| (*n).to_owned()).collect(),
    })
}

fn adopt(bindings: &[(&str, u32)]) -> Mutation {
    Mutation::Command(MetadataCommand::AdoptFields {
        bindings: bindings
            .iter()
            .map(|(n, i)| ((*n).to_owned(), *i))
            .collect(),
    })
}

/// The unit of `mutations` as a proposer builds it: a namespace's work names
/// the store's namespace first, the deployment's own needs none.
fn unit(mutations: impl IntoIterator<Item = Mutation>) -> Vec<Mutation> {
    let mutations: Vec<Mutation> = mutations.into_iter().collect();
    if mutations.iter().any(Mutation::requires_namespace) {
        crate::engine::scope::store_unit(mutations)
    } else {
        mutations
    }
}

fn apply(engine: &StorageEngine, commit_ts: u64, mutation: Mutation) {
    engine
        .apply_proposal_at(&unit([mutation]), commit_ts)
        .unwrap();
}

fn conditional(expect: &[(&[u8], Option<&[u8]>)], put: &[(&[u8], &[u8])]) -> Mutation {
    Mutation::Command(MetadataCommand::ConditionalRegistryWrite {
        expect: expect
            .iter()
            .map(|(k, v)| (k.to_vec(), v.map(<[u8]>::to_vec)))
            .collect(),
        put: put.iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect(),
    })
}

/// A conditional registry write lands only while every record it names
/// holds the bytes it expects, as the registry stands when it applies: an
/// earlier write applied first (whatever its timestamp) makes it write
/// nothing, and an absent record is a condition of its own.
#[test]
fn a_conditional_registry_write_is_decided_in_application_order() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let read = |key: &[u8]| {
        engine
            .get(Partition::Registry, key)
            .unwrap()
            .map(|v| v.to_vec())
    };
    // Absent as expected: written.
    apply(
        &engine,
        oracle.next().as_raw(),
        conditional(&[(b"consumer:a", None)], &[(b"consumer:a", b"live")]),
    );
    assert_eq!(read(b"consumer:a").as_deref(), Some(&b"live"[..]));
    // A write of the record applied first, at a lower timestamp than the
    // condition's own: the condition sees it and writes nothing.
    let ending_ts = oracle.next().as_raw();
    let ack_ts = oracle.next().as_raw() - 1;
    engine
        .apply_proposal_at(
            &[Mutation::Put {
                partition: PartitionId::Registry,
                key: b"consumer:a".to_vec(),
                value: b"acked".to_vec(),
            }],
            ack_ts,
        )
        .unwrap();
    apply(
        &engine,
        ending_ts,
        conditional(
            &[(b"consumer:a", Some(b"live")), (b"basis:mvcc", None)],
            &[(b"consumer:a", b"ended")],
        ),
    );
    assert_eq!(read(b"consumer:a").as_deref(), Some(&b"acked"[..]));
    // Holding again, with every condition met: written.
    apply(
        &engine,
        oracle.next().as_raw(),
        conditional(
            &[(b"consumer:a", Some(b"acked")), (b"basis:mvcc", None)],
            &[(b"consumer:a", b"ended")],
        ),
    );
    assert_eq!(read(b"consumer:a").as_deref(), Some(&b"ended"[..]));
}

/// A conditional registry write is routed by the registry partition when an
/// entry is applied to some trees only (a rebuild replaying the log into one
/// tree, a recovery whose trees hold the entry or not): replayed into the
/// registry it is decided and lands; skipped for a registry that already
/// holds it, it is not decided again over the state it produced.
#[test]
fn a_conditional_registry_write_follows_the_registry_partition() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let write = conditional(&[(b"consumer:r", None)], &[(b"consumer:r", b"live")]);
    let read = || {
        engine
            .get(Partition::Registry, b"consumer:r")
            .unwrap()
            .map(|v| v.to_vec())
    };
    // Only the registry takes the entry: it lands.
    engine
        .apply_raft_proposal(
            std::slice::from_ref(&write),
            oracle.next().as_raw(),
            1,
            0,
            |tree| tree.partition() != Some(Partition::Registry),
        )
        .unwrap();
    assert_eq!(read().as_deref(), Some(&b"live"[..]));
    // Every tree but the registry takes the next one: nothing changes.
    let ending = conditional(
        &[(b"consumer:r", Some(b"live"))],
        &[(b"consumer:r", b"ended")],
    );
    engine
        .apply_raft_proposal(&[ending], oracle.next().as_raw(), 2, 0, |tree| {
            tree.partition() == Some(Partition::Registry)
        })
        .unwrap();
    assert_eq!(read().as_deref(), Some(&b"live"[..]));
}

/// New names get the next ids in the order the batch lists them; a name
/// already bound, or listed twice, keeps its one id.
#[test]
fn registration_assigns_increasing_ids_in_batch_order() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register(&["b", "a", "b"]));
    apply(&engine, oracle.next().as_raw(), register(&["a", "c"]));
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("b"), Some(1));
    assert_eq!(dictionary.lookup("a"), Some(2));
    assert_eq!(dictionary.lookup("c"), Some(3));
    assert_eq!(dictionary.len(), 3);
    // One name read alone says the same.
    assert_eq!(field_id(&engine, "c").unwrap(), Some(3));
    assert_eq!(field_id(&engine, "unbound").unwrap(), None);
    assert_eq!(field_frontier(&engine).unwrap(), 3);
}

/// Proposals can apply in another order than their commit timestamps sort
/// in (a new leader's entries after an old leader's with later stamps). The
/// decision follows application order; stamps change nothing, because no
/// record is ever written twice.
#[test]
fn application_order_decides_even_against_reversed_timestamps() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let early = oracle.next().as_raw();
    let late = oracle.next().as_raw();
    apply(&engine, late, register(&["first"]));
    apply(&engine, early, register(&["second"]));
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("first"), Some(1));
    assert_eq!(dictionary.lookup("second"), Some(2));
}

/// A batch the id space cannot hold publishes nothing, not the part of it
/// that fits.
#[test]
fn an_exhausted_id_space_refuses_the_whole_batch() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(
        &engine,
        oracle.next().as_raw(),
        adopt(&[("last", u32::MAX)]),
    );
    apply(&engine, oracle.next().as_raw(), register(&["x", "y"]));
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("x"), None);
    assert_eq!(dictionary.lookup("y"), None);
    assert_eq!(dictionary.len(), 1);
}

/// A batch over the size limit publishes nothing.
#[test]
fn an_oversized_batch_is_refused() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let names: Vec<String> = (0..=coordinode_core::graph::intern::MAX_REGISTRATION_BATCH)
        .map(|i| format!("n{i}"))
        .collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    apply(&engine, oracle.next().as_raw(), register(&refs));
    assert!(load_field_dictionary(&engine).unwrap().is_empty());
}

/// Adoption publishes exactly the ids given, accepts bindings already held,
/// and refuses, as a whole, a batch that contradicts one.
#[test]
fn adoption_keeps_ids_and_refuses_contradictions() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(
        &engine,
        oracle.next().as_raw(),
        adopt(&[("a", 5), ("b", 9)]),
    );
    apply(
        &engine,
        oracle.next().as_raw(),
        adopt(&[("a", 5), ("c", 10)]),
    );
    // `b` would get a second id: nothing of this batch is published.
    apply(
        &engine,
        oracle.next().as_raw(),
        adopt(&[("d", 11), ("b", 12)]),
    );
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("a"), Some(5));
    assert_eq!(dictionary.lookup("b"), Some(9));
    assert_eq!(dictionary.lookup("c"), Some(10));
    assert_eq!(dictionary.lookup("d"), None);
    // Registration continues above the adopted frontier.
    apply(&engine, oracle.next().as_raw(), register(&["e"]));
    assert_eq!(
        load_field_dictionary(&engine).unwrap().lookup("e"),
        Some(11)
    );
}

/// Records that disagree are reported, not repaired into a dictionary.
#[test]
fn inconsistent_records_fail_the_load() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register(&["a", "b"]));
    engine
        .put(Partition::Schema, &field_name_key("a"), &2u32.to_be_bytes())
        .unwrap();
    assert!(matches!(
        load_field_dictionary(&engine),
        Err(StorageError::FieldDictionary(_))
    ));

    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register(&["a"]));
    engine
        .put(Partition::Schema, &field_id_key(1), &[0xFF])
        .unwrap();
    assert!(matches!(
        load_field_dictionary(&engine),
        Err(StorageError::FieldDictionary(DictionaryError::Malformed(_)))
    ));

    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register(&["a"]));
    engine
        .delete(Partition::Schema, &field_name_key("a"))
        .unwrap();
    assert!(load_field_dictionary(&engine).is_err());
}

/// The bindings above a frontier are the ones registered after it.
#[test]
fn bindings_above_a_frontier() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register(&["a", "b"]));
    apply(&engine, oracle.next().as_raw(), register(&["c"]));
    assert_eq!(
        field_bindings_above(&engine, 2).unwrap(),
        vec![("c".to_owned(), 3)]
    );
    assert!(field_bindings_above(&engine, 3).unwrap().is_empty());
    assert!(field_bindings_above(&engine, u32::MAX).unwrap().is_empty());
}

/// Every applied binding moves the dictionary generation; a batch that
/// registers nothing new does not.
#[test]
fn applied_bindings_move_the_generation() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let start = engine.field_dictionary_generation();
    apply(&engine, oracle.next().as_raw(), register(&["a"]));
    let after = engine.field_dictionary_generation();
    assert!(after > start);
    apply(&engine, oracle.next().as_raw(), register(&["a"]));
    assert_eq!(engine.field_dictionary_generation(), after);
}

/// Only the first command of a proposal is decided: a second one would
/// decide against a dictionary lacking the first one's bindings.
#[test]
fn a_second_command_in_one_proposal_is_refused() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    engine
        .apply_proposal_at(
            &unit([register(&["a"]), register(&["b"])]),
            oracle.next().as_raw(),
        )
        .unwrap();
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("a"), Some(1));
    assert_eq!(dictionary.lookup("b"), None);
}

/// On the journalled path the journal records the decided bindings, so a
/// crash before any flush replays exactly the ids the live apply chose.
#[test]
fn journalled_bindings_replay_as_decided() {
    let dir = TempDir::new().unwrap();
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).unwrap();
        engine
            .commit_journaled(&unit([register(&["x", "y"])]), oracle.next().as_raw())
            .unwrap();
        engine
            .commit_journaled(&unit([register(&["z"])]), oracle.next().as_raw())
            .unwrap();
        // Dropped without a flush: only the journal holds the bindings.
    }
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).unwrap();
    let dictionary = load_field_dictionary(&engine).unwrap();
    assert_eq!(dictionary.lookup("x"), Some(1));
    assert_eq!(dictionary.lookup("y"), Some(2));
    assert_eq!(dictionary.lookup("z"), Some(3));
}

/// Concurrent registrations through the journal each land whole, with
/// distinct ids, and the same after a replay.
#[test]
fn concurrent_journalled_registrations_get_distinct_ids() {
    let dir = TempDir::new().unwrap();
    let live = {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).unwrap();
        std::thread::scope(|scope| {
            for t in 0..8 {
                let engine = &engine;
                let oracle = &oracle;
                scope.spawn(move || {
                    for i in 0..20 {
                        let name = format!("t{t}_{i}");
                        engine
                            .commit_journaled(&unit([register(&[&name])]), oracle.next().as_raw())
                            .unwrap();
                    }
                });
            }
        });
        let dictionary = load_field_dictionary(&engine).unwrap();
        assert_eq!(dictionary.len(), 160);
        assert_eq!(dictionary.frontier(), 160);
        dictionary.to_bytes().unwrap()
    };
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).unwrap();
    assert_eq!(
        load_field_dictionary(&engine).unwrap().to_bytes().unwrap(),
        live,
        "a replay must reproduce the live bindings"
    );
}

/// A load that runs while bindings are being applied sees each binding whole
/// or not at all: its two records land together, so a reader never finds a
/// name record without the id record it points to.
#[test]
fn a_load_during_registrations_sees_whole_bindings() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for i in 0..2_000 {
                let name = format!("f{i}");
                apply(&engine, oracle.next().as_raw(), register(&[&name]));
            }
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        while !done.load(std::sync::atomic::Ordering::Acquire) {
            let loaded = load_field_dictionary(&engine);
            assert!(
                loaded.is_ok(),
                "a load during registrations saw a torn binding: {:?}",
                loaded.err()
            );
            let above = field_bindings_above(&engine, 0);
            assert!(
                above.is_ok(),
                "a refresh during registrations saw a torn binding: {:?}",
                above.err()
            );
        }
    });
    assert_eq!(load_field_dictionary(&engine).unwrap().len(), 2_000);
}

fn grant(base: u64, ceiling: u64, token: u8) -> Mutation {
    Mutation::Command(MetadataCommand::GrantNodeLease {
        base,
        ceiling,
        token: [token; NODE_LEASE_TOKEN_LEN],
    })
}

/// A grant from the current ceiling is recorded; a grant from a ceiling that
/// has moved on is refused, whatever timestamps the two carry.
#[test]
fn a_lease_is_granted_only_from_the_current_ceiling() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    assert_eq!(node_lease_ceiling(&engine).unwrap(), 0);
    let early = oracle.next().as_raw();
    let late = oracle.next().as_raw();
    apply(&engine, late, grant(0, 100, 1));
    // Read the same base, applied after the first: refused.
    apply(&engine, early, grant(0, 100, 2));
    assert_eq!(node_lease_ceiling(&engine).unwrap(), 100);
    assert_eq!(
        node_lease_holder(&engine, 100).unwrap(),
        Some([1; NODE_LEASE_TOKEN_LEN])
    );
    apply(&engine, oracle.next().as_raw(), grant(100, 200, 3));
    assert_eq!(node_lease_ceiling(&engine).unwrap(), 200);
    assert_eq!(
        node_lease_holder(&engine, 200).unwrap(),
        Some([3; NODE_LEASE_TOKEN_LEN])
    );
}

/// A grant that is not a range, or leaves the NodeId space, is refused.
#[test]
fn a_lease_outside_the_id_space_is_refused() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), grant(0, 0, 1));
    apply(
        &engine,
        oracle.next().as_raw(),
        grant(0, NODE_ID_MAX_SEQUENCE + 1, 1),
    );
    assert_eq!(node_lease_ceiling(&engine).unwrap(), 0);
}

#[test]
fn a_command_touches_only_the_schema_partition() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    engine
        .apply_proposal_at(
            &unit([
                register(&["a"]),
                Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:x".to_vec(),
                    value: b"v".to_vec(),
                },
            ]),
            oracle.next().as_raw(),
        )
        .unwrap();
    assert_eq!(bound_id(&engine, "a").unwrap(), Some(1));
    assert_eq!(bound_name(&engine, 1).unwrap().as_deref(), Some("a"));
    assert!(engine.get(Partition::Node, b"node:x").unwrap().is_some());
}

/// A journaled command that decides nothing (its names are bound already, or
/// it is refused) has nothing to record: it takes no journal entry, so it
/// pays no durable append. Proposers that lose a registration race hit this
/// on every name the winner bound.
#[test]
fn a_journaled_command_that_decides_nothing_appends_nothing() {
    let dir = TempDir::new().unwrap();
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).unwrap();
    let journaled = |engine: &StorageEngine| engine.oplog_read_since(0).unwrap().unwrap().len();

    engine
        .commit_journaled(&unit([register(&["a"])]), oracle.next().as_raw())
        .unwrap();
    let after_binding = journaled(&engine);

    engine
        .commit_journaled(&unit([register(&["a"])]), oracle.next().as_raw())
        .unwrap();
    let too_long = "x".repeat(usize::from(u16::MAX) + 1);
    engine
        .commit_journaled(
            &unit([register(&[too_long.as_str()])]),
            oracle.next().as_raw(),
        )
        .unwrap();
    assert_eq!(
        journaled(&engine),
        after_binding,
        "a bound name and a refused batch append nothing"
    );

    engine
        .commit_journaled(&unit([register(&["a", "b"])]), oracle.next().as_raw())
        .unwrap();
    assert_eq!(journaled(&engine), after_binding + 1, "a new binding does");
    assert_eq!(bound_id(&engine, "b").unwrap(), Some(2));
}

fn record_pair(engine: u32, host_epoch: u64) -> Mutation {
    Mutation::Command(MetadataCommand::RecordGroupPair {
        pair: VersionPair { engine, host_epoch },
    })
}

/// The group's pair records are numbered in application order; a leader
/// re-elected at the pair already recorded adds none, and a move to any
/// other pair, the host epoch alone included, adds the next one.
#[test]
fn group_pair_records_follow_application_order() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    assert_eq!(recorded_group_pair(&engine).unwrap(), None);
    apply(&engine, oracle.next().as_raw(), record_pair(1, 0));
    apply(&engine, oracle.next().as_raw(), record_pair(1, 0));
    let first = recorded_group_pair(&engine).unwrap().unwrap();
    assert_eq!(first.seq, 1);
    assert_eq!(
        first.pair,
        VersionPair {
            engine: 1,
            host_epoch: 0
        }
    );

    apply(&engine, oracle.next().as_raw(), record_pair(1, 7));
    let moved = recorded_group_pair(&engine).unwrap().unwrap();
    assert_eq!(moved.seq, 2);
    assert_eq!(moved.pair.host_epoch, 7);
    assert!(moved.is_later_than(&first));

    // A record of the earlier pair after the move is a new record too: the
    // log, not the pair's value, orders them.
    apply(&engine, oracle.next().as_raw(), record_pair(1, 0));
    assert_eq!(recorded_group_pair(&engine).unwrap().unwrap().seq, 3);
}

fn record_deployment(byte: u8) -> Mutation {
    Mutation::Command(MetadataCommand::RecordDeployment {
        id: coordinode_core::group::DeploymentId([byte; 16]),
    })
}

/// The first deployment record stands: a later one, from a leader that
/// raced the founder or a replay, changes nothing, so every member and
/// every restart sees the identity the deployment was founded with.
#[test]
fn the_first_deployment_record_stands() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    assert_eq!(recorded_deployment(&engine).unwrap(), None);
    apply(&engine, oracle.next().as_raw(), record_deployment(1));
    apply(&engine, oracle.next().as_raw(), record_deployment(2));
    assert_eq!(
        recorded_deployment(&engine).unwrap(),
        Some(coordinode_core::group::DeploymentId([1; 16]))
    );
}

/// A member that joined a group belongs to the deployment it was enrolled
/// in until the deployment's record reaches it, which a joiner installing
/// the group's state from a snapshot never receives; the record, once
/// there, is what the store belongs to.
#[test]
fn a_joined_store_belongs_to_the_deployment_it_was_enrolled_in() {
    use coordinode_core::group::{DeploymentId, ENROLLED_DEPLOYMENT_KEY};

    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    assert_eq!(bound_deployment(&engine).unwrap(), None);
    engine
        .put(Partition::Deployment, ENROLLED_DEPLOYMENT_KEY, &[3; 16])
        .unwrap();
    assert_eq!(
        bound_deployment(&engine).unwrap(),
        Some(DeploymentId([3; 16]))
    );
    apply(&engine, oracle.next().as_raw(), record_deployment(3));
    assert_eq!(
        bound_deployment(&engine).unwrap(),
        Some(DeploymentId([3; 16]))
    );
}

/// A retired identity reads as retired, and an identity it is a prefix of,
/// or that is a prefix of it, does not.
#[test]
fn a_retired_identity_is_retired_alone() {
    let dir = TempDir::new().unwrap();
    let (engine, _) = open(&dir);
    assert!(!identity_retired(&engine, b"spiffe://td/a").unwrap());
    engine
        .put(
            Partition::Deployment,
            &coordinode_core::group::retired_identity_key(b"spiffe://td/a"),
            &[],
        )
        .unwrap();
    assert!(identity_retired(&engine, b"spiffe://td/a").unwrap());
    assert!(!identity_retired(&engine, b"spiffe://td/ab").unwrap());
    assert!(!identity_retired(&engine, b"spiffe://td/").unwrap());
}

fn bind_labels(names: &[&str]) -> Mutation {
    Mutation::Command(MetadataCommand::RegisterNames {
        kind: coordinode_core::schema::names::GraphNameKind::Label,
        names: names.iter().map(|n| (*n).to_owned()).collect(),
    })
}

/// The binding of label `name` as the store holds it now.
fn label_binding(
    engine: &StorageEngine,
    name: &str,
) -> Option<coordinode_core::schema::label_id::LabelBinding> {
    engine
        .get(
            Partition::Schema,
            &coordinode_core::schema::definition::encode_label_current_revision_key(name),
        )
        .unwrap()
        .map(|bytes| coordinode_core::schema::label_id::LabelBinding::decode(&bytes).unwrap())
}

/// Two first uses of one label converge: the binding applied first stands,
/// the second changes nothing, and new names take the identities after the
/// newest issued in the order the batch lists them, even when proposals
/// apply against their timestamps' order.
#[test]
fn concurrent_label_bindings_converge_on_one_identity() {
    use coordinode_core::schema::label_id::BindingState;
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let early = oracle.next().as_raw();
    let late = oracle.next().as_raw();
    apply(&engine, late, bind_labels(&["Goal", "Thing", "Goal"]));
    apply(&engine, early, bind_labels(&["Thing", "Task"]));
    let goal = label_binding(&engine, "Goal").unwrap();
    let thing = label_binding(&engine, "Thing").unwrap();
    let task = label_binding(&engine, "Task").unwrap();
    assert_eq!(goal.state, BindingState::Implicit);
    assert_eq!(
        [goal.id.get(), thing.id.get(), task.id.get()],
        [1, 2, 3],
        "in application order, each name once"
    );
    assert_eq!(label_frontier(&engine).unwrap(), Some(task.id));
}

/// A retired name is bound again to a new identity, never the retired one;
/// a binding stamped below the retirement's own version publishes nothing,
/// since it would read as older than the retirement, and its proposer
/// retries at a later stamp.
#[test]
fn a_retired_label_is_rebound_only_above_its_retirement() {
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let below = oracle.next().as_raw();
    apply(&engine, oracle.next().as_raw(), bind_labels(&["Goal"]));
    let first = label_binding(&engine, "Goal").unwrap();
    let retired = LabelBinding {
        state: BindingState::Retired,
        ..first
    };
    engine
        .apply_proposal_at(
            &unit([Mutation::Put {
                partition: PartitionId::Schema,
                key: coordinode_core::schema::definition::encode_label_current_revision_key("Goal"),
                value: retired.encode().to_vec(),
            }]),
            oracle.next().as_raw(),
        )
        .unwrap();

    apply(&engine, below, bind_labels(&["Goal"]));
    assert_eq!(
        label_binding(&engine, "Goal").unwrap().state,
        BindingState::Retired,
        "stamped below the retirement: nothing published"
    );

    apply(&engine, oracle.next().as_raw(), bind_labels(&["Goal"]));
    let again = label_binding(&engine, "Goal").unwrap();
    assert_eq!(again.state, BindingState::Implicit);
    assert!(again.id > first.id, "a new identity, never the retired one");
}

/// Another founder lands its binding and then its history between this
/// store's two reads. Whichever read comes first, the store must not take
/// that history for one whose binding was lost: it reads the founder's
/// binding back, or proposes a candidate the ordered decision will drop.
#[test]
fn a_founder_landing_between_the_reads_is_not_a_lost_binding() {
    use std::cell::Cell;

    let founded = DeploymentId([7; 16]);
    // Reads made so far; the other founder lands after the first one.
    let reads = Cell::new(0u32);
    let landed = || {
        let before = reads.get();
        reads.set(before + 1);
        before > 0
    };
    let candidate = founding_candidate_from(|| Ok(landed()), || Ok(landed().then_some(founded)));
    assert!(
        candidate.is_ok(),
        "the founder's history taken for an unbound store's: {candidate:?}"
    );
    assert_eq!(reads.get(), 2);

    // History with no binding at all stays refused.
    assert!(matches!(
        founding_candidate_from(|| Ok(true), || Ok(None)),
        Err(StorageError::HistoryDomainMissing)
    ));
    // A bound store reads its binding back.
    assert_eq!(
        founding_candidate_from(|| Ok(true), || Ok(Some(founded))).unwrap(),
        founded
    );
}

fn register_types(names: &[&str]) -> Mutation {
    Mutation::Command(MetadataCommand::RegisterNames {
        kind: GraphNameKind::RelationshipType,
        names: names.iter().map(|n| (*n).to_owned()).collect(),
    })
}

/// Two first uses of one relationship type converge on one record, whatever
/// the order of their timestamps, and neither registers a label of the name.
/// The record is the name alone: no definition, no revision.
#[test]
fn concurrent_type_registrations_converge_on_the_name() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let early = oracle.next().as_raw();
    let late = oracle.next().as_raw();
    apply(&engine, late, register_types(&["KNOWS", "LIKES", "KNOWS"]));
    apply(&engine, early, register_types(&["LIKES", "OWNS"]));
    assert_eq!(
        edge_type_names(&engine, None).unwrap(),
        ["KNOWS", "LIKES", "OWNS"]
    );
    assert!(edge_type_known(&engine, "OWNS").unwrap());
    assert!(!edge_type_known(&engine, "OWN").unwrap());
    assert!(label_binding(&engine, "KNOWS").is_none());
    let definition = crate::engine::cardinality::read_edge_type(
        &engine,
        None,
        "KNOWS",
        crate::engine::cardinality::decode_edge_type,
    );
    assert!(definition.unwrap().is_none());
}

/// The names of the types are paid for before they are copied, once for all
/// the revisions of a definition, and stay paid for as the list holds them;
/// without the room the reading ends with nothing kept, and a cancelled one
/// ends among the revisions of one type.
#[test]
fn type_names_are_paid_for_once_whatever_their_revisions() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};
    use coordinode_core::schema::definition::encode_edge_type_schema_key;

    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let long = "L".repeat(10_000);
    apply(
        &engine,
        oracle.next().as_raw(),
        register_types(&["OWNS", &long]),
    );
    for revision in 1..=CHECK_EVERY {
        let key = encode_edge_type_schema_key("KNOWS", revision);
        engine.put(Partition::Schema, &key, b"a revision").unwrap();
    }
    let read = |budget: &QueryBudget| {
        let mut paid = budget.empty_charge();
        let names = edge_type_names(&engine, Some(&mut paid));
        names.map(|names| (names, paid.bytes()))
    };

    let enough = QueryBudget::new(u64::MAX);
    let (names, paid) = read(&enough).unwrap();
    assert_eq!(names, ["KNOWS", &long, "OWNS"]);
    let held = names.iter().map(|n| size_of::<String>() + n.len());
    assert_eq!(paid, held.sum::<usize>() as u64);
    let peak = enough.memory_peak();
    assert!(
        peak < 2 * long.len() as u64,
        "{peak} bytes: each name is there once"
    );
    assert_eq!(read(&QueryBudget::new(peak)).unwrap().0, names);

    let short = QueryBudget::new(long.len() as u64);
    let refused = read(&short);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(short.memory_used(), 0, "given back");

    let cancelled = QueryBudget::new(u64::MAX);
    cancelled.cancel();
    let stopped = read(&cancelled);
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
}

/// A known type is written nothing for, registered or defined; an invalid
/// batch registers none of its names.
#[test]
fn a_type_registration_writes_only_what_is_missing() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    apply(&engine, oracle.next().as_raw(), register_types(&["KNOWS"]));
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_current_revision_key("DEFINED"),
            &1u64.to_be_bytes(),
        )
        .unwrap();
    let effects = |names: &[&str]| {
        let names: Vec<String> = names.iter().map(|n| (*n).to_owned()).collect();
        name_registration_effects(&engine, GraphNameKind::RelationshipType, &names, 1)
            .unwrap()
            .len()
    };
    assert_eq!(effects(&["KNOWS", "DEFINED"]), 0);
    assert_eq!(effects(&["KNOWS", "NEW", "NEW"]), 1);
    assert_eq!(effects(&["NEW", ""]), 0);
    let labels = ["New".to_owned(), String::new()];
    assert!(
        name_registration_effects(&engine, GraphNameKind::Label, &labels, 1)
            .unwrap()
            .is_empty()
    );
}

/// A namespace knows the types used in it alone.
#[test]
fn a_type_is_known_to_its_namespace() {
    let dir = TempDir::new().unwrap();
    let (engine, oracle) = open(&dir);
    let other = engine
        .deployment()
        .engine(engine.deployment().create_namespace("other").unwrap())
        .unwrap();
    apply(&engine, oracle.next().as_raw(), register_types(&["KNOWS"]));
    assert!(edge_type_known(&engine, "KNOWS").unwrap());
    assert!(!edge_type_known(&other, "KNOWS").unwrap());
    assert!(edge_type_names(&other, None).unwrap().is_empty());
}
