use std::path::Path;

use coordinode_core::graph::node::{
    NodeId, NodeRecord, VersionBounds, encode_node_history_prefix, encode_node_key,
    encode_temporal_node_key,
};
use coordinode_core::schema::label_id::LabelId;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

fn config(data: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        data,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn record(label: u32) -> NodeRecord {
    NodeRecord::new(LabelId::new(label).expect("a non-zero label id"))
}

/// A 0.13 assertion of a whole state, as that release stored it.
fn old_state(bounds: VersionBounds, record: &NodeRecord) -> Vec<u8> {
    let mut flags = 0u8;
    if bounds.deleted {
        flags |= 1;
    }
    if bounds.valid_to.is_some() {
        flags |= 2;
    }
    let mut out = vec![1, flags];
    if let Some(end) = bounds.valid_to {
        out.extend_from_slice(&end.to_be_bytes());
    }
    out.extend_from_slice(&record.to_msgpack().expect("encode"));
    out
}

fn assertion_key(node: NodeId, valid_from: i64, commit: u64) -> Vec<u8> {
    let mut key = encode_node_history_prefix(1, node, valid_from);
    key.extend_from_slice(&commit.to_be_bytes());
    key
}

/// The versions of `node` known at `known_at`, read back by this build:
/// valid start, bounds and the label of the state.
fn known_at(engine: &StorageEngine, node: NodeId, known_at: u64) -> Vec<(i64, VersionBounds, u32)> {
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut out = Vec::new();
    coordinode_modality::LocalNodeStore::versions_known_at::<coordinode_modality::StoreError>(
        engine,
        1,
        node,
        coordinode_core::txn::timestamp::Timestamp::from_raw(known_at),
        &budget,
        |valid_from, bounds, bytes| {
            let record = NodeRecord::from_msgpack(bytes).expect("a record");
            out.push((
                valid_from,
                bounds,
                record.primary_label().expect("a label").get(),
            ));
            Ok(())
        },
    )
    .expect("history read");
    out
}

/// A 0.13 store keeps each version of a temporal node in the node partition
/// and each assertion as a full record. After the migration the versions
/// are in the timeline under the same keys, nodes' own records stay where
/// they are, and the history answers what was known at each commit as
/// before: a correction from its own commit on, a removal hiding the
/// version from its commit on, bounds kept. A second survey finds nothing.
#[test]
fn a_013_temporal_store_moves_into_the_timeline() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    let node = NodeId::from_raw(7);
    let ended = VersionBounds {
        valid_to: Some(50),
        deleted: false,
    };
    {
        let engine = StorageEngine::open(&config(&data)).expect("open");
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                &record(9).to_msgpack().expect("encode"),
            )
            .expect("an ordinary node");
        for (valid_from, label) in [(10, 1), (50, 2)] {
            engine
                .put(
                    Partition::Node,
                    &encode_temporal_node_key(1, node, valid_from),
                    &record(label).to_msgpack().expect("encode"),
                )
                .expect("a version");
        }
        // Commit 100 states both versions, 200 corrects the first, 300
        // removes the second.
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 100),
                &old_state(ended, &record(1)),
            )
            .expect("assertion");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 50, 100),
                &old_state(VersionBounds::default(), &record(2)),
            )
            .expect("assertion");
        engine
            .put(
                Partition::NodeHistory,
                &assertion_key(node, 10, 200),
                &old_state(ended, &record(3)),
            )
            .expect("assertion");
        engine
            .put(Partition::NodeHistory, &assertion_key(node, 50, 300), &[0])
            .expect("removal");
        engine.persist().expect("persist");
    }

    let found = crate::survey(&data).expect("survey");
    let findings: Vec<_> = found.iter().flat_map(|(_, f)| f).collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].detail.contains("2 temporal node versions"),
        "{}",
        findings[0].detail
    );
    assert!(
        findings[0].detail.contains("4 history assertions"),
        "{}",
        findings[0].detail
    );

    crate::apply(&data, "r949").expect("apply");

    let engine = StorageEngine::open(&config(&data)).expect("reopen");
    for valid_from in [10, 50] {
        let key = encode_temporal_node_key(1, node, valid_from);
        assert!(
            engine.get(Partition::Node, &key).expect("read").is_none(),
            "moved out"
        );
        assert!(
            engine
                .get(Partition::NodeHistory, &key)
                .expect("read")
                .is_some(),
            "moved in"
        );
    }
    assert!(
        engine
            .get(Partition::Node, &encode_node_key(1, NodeId::from_raw(3)))
            .expect("read")
            .is_some(),
        "an ordinary node stays"
    );
    assert!(known_at(&engine, node, 99).is_empty());
    assert_eq!(
        known_at(&engine, node, 100),
        [(10, ended, 1), (50, VersionBounds::default(), 2)]
    );
    assert_eq!(
        known_at(&engine, node, 200),
        [(10, ended, 3), (50, VersionBounds::default(), 2)]
    );
    assert_eq!(known_at(&engine, node, 300), [(10, ended, 3)]);
    drop(engine);

    let again = crate::survey(&data).expect("survey again");
    assert!(
        again.iter().all(|(_, f)| f.is_empty()),
        "nothing left of the 0.13 shape: {:?}",
        again.iter().map(|(_, f)| f).collect::<Vec<_>>()
    );
}

/// A store holding nothing of the 0.13 shape is not a finding.
#[test]
fn a_current_store_is_left_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    {
        let engine = StorageEngine::open(&config(&data)).expect("open");
        engine
            .put(
                Partition::Node,
                &encode_node_key(1, NodeId::from_raw(3)),
                &record(9).to_msgpack().expect("encode"),
            )
            .expect("an ordinary node");
        engine.persist().expect("persist");
    }
    let found = crate::survey(&data).expect("survey");
    assert!(
        found.iter().all(|(_, f)| f.is_empty()),
        "{:?}",
        found.iter().map(|(_, f)| f).collect::<Vec<_>>()
    );
}

/// A 0.13 assertion decodes to what that release encoded, its bounds
/// included; a state cut short is refused, and bytes of no 0.13 assertion
/// (this build's directory entries among them) are not taken for one.
#[test]
fn old_assertions_decode_and_others_are_not_taken_for_them() {
    use super::OldAssertion;
    for bounds in [
        VersionBounds::default(),
        VersionBounds {
            valid_to: Some(-3),
            deleted: false,
        },
        VersionBounds {
            valid_to: Some(i64::MAX),
            deleted: true,
        },
        VersionBounds {
            valid_to: None,
            deleted: true,
        },
    ] {
        assert_eq!(
            super::decode_old(&old_state(bounds, &record(4))).expect("decode"),
            Some(OldAssertion::State(bounds, record(4)))
        );
    }
    assert_eq!(
        super::decode_old(&[0]).expect("decode"),
        Some(OldAssertion::Removed)
    );
    assert!(
        super::decode_old(&[1, 2, 0, 0]).is_err(),
        "a state cut short"
    );
    for bytes in [&[][..], &[0, 0], &[2], &[1, 4], &[0x10, 0, 0, 0, 0]] {
        assert_eq!(
            super::decode_old(bytes).expect("no 0.13 shape"),
            None,
            "{bytes:?}"
        );
    }
}
