use std::sync::Arc;

use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::UNKNOWN_REVISION;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::error::StorageError;

use super::*;

const INDEX: (u32, u32) = (3, 5);

fn open() -> (Arc<StorageEngine>, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(StorageEngine::open_embedded(&config, oracle).expect("open"));
    (engine, dir)
}

fn key(node: u64) -> Vec<u8> {
    encode_vec_f32_key(INDEX.0, INDEX.1, node).to_vec()
}

/// What the tree has for `node`, with the revision of the row, which may be
/// unknown.
fn stored(engine: &StorageEngine, node: u64) -> Option<(Vec<u8>, u64)> {
    let row = engine.get_conditioned(Partition::VectorF32, &key(node));
    row.expect("read")
        .map(|(value, revision)| (value.to_vec(), revision))
}

/// The nodes have 1.0, 2.0 and 3.0. The tree has the first, another vector
/// for the second and none for the third. Bugs prevented: a repaired row was
/// given the number of its own write for a revision, which reads as a commit
/// that never was; and the next repair of the tree failed on the row whose
/// revision the one before had left unknown.
fn assert_only_a_surviving_row_has_a_revision(damaged: bool) {
    let (engine, _dir) = open();
    for (node, held) in [(1, 1.0), (2, 9.0)] {
        engine
            .put(Partition::VectorF32, &key(node), &encode_f32_value(&[held]))
            .expect("put");
    }
    let before = stored(&engine, 1).expect("the first vector");
    assert_ne!(before.1, UNKNOWN_REVISION, "it was written with a revision");

    for when in ["first repair", "second repair"] {
        let repaired = repair_exact_vectors(&engine, None, damaged, |vectors| {
            for (node, vector) in [(1, 1.0), (2, 2.0), (3, 3.0)] {
                vectors.give(INDEX, NodeId::from_raw(node), &[vector])?;
            }
            Ok(())
        })
        .expect(when);
        assert!(
            matches!(repaired, Rebuild::Rebuilt { .. }),
            "{when}: {repaired:?}"
        );

        assert_eq!(
            stored(&engine, 1).as_ref(),
            Some(&before),
            "{when}: the row that survived"
        );
        for (node, vector) in [(2, 2.0), (3, 3.0)] {
            assert_eq!(
                stored(&engine, node),
                Some((encode_f32_value(&[vector]).to_vec(), UNKNOWN_REVISION)),
                "{when}, node {node}: nothing tells when it was written"
            );
            let versioned = engine.read_versioned(Partition::VectorF32, &key(node), |found| {
                found.map(|(value, version)| (value.to_vec(), version))
            });
            assert!(
                matches!(
                    versioned,
                    Err(StorageError::RevisionUnavailable { partition })
                        if partition == Partition::VectorF32.name()
                ),
                "{when}, node {node}: {versioned:?}"
            );
        }
    }
}

#[test]
fn a_replaced_tree_has_only_the_revisions_that_survived() {
    assert_only_a_surviving_row_has_a_revision(true);
}

#[test]
fn a_tree_added_to_has_only_the_revisions_that_survived() {
    assert_only_a_surviving_row_has_a_revision(false);
}
