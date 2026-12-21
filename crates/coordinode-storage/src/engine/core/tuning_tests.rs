//! The settings a running store retunes in every tree it has open: the
//! shared block cache's size, the scans' read-ahead, and the flush strategy
//! of the devices under it.

use std::path::Path;

use super::StorageEngine;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;
use crate::engine::scope::{Scope, TreeId};

fn config(dir: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// The read-ahead limit `tree`'s scans open with now.
fn read_ahead(tree: &lsm_tree::AnyTree) -> u32 {
    match tree {
        lsm_tree::AnyTree::Standard(tree) => tree.runtime_config().scan_read_ahead,
        lsm_tree::AnyTree::Blob(tree) => tree.index.runtime_config().scan_read_ahead,
    }
}

/// Every open tree's read-ahead limit, with the tree it is of.
fn read_aheads(engine: &StorageEngine) -> Vec<(TreeId, u32)> {
    engine
        .coordinator
        .sets()
        .list()
        .iter()
        .map(|(id, tree)| (*id, read_ahead(tree)))
        .collect()
}

/// A store opens every tree with the read-ahead its configuration names, the
/// engine's own default unless it names one.
#[test]
fn every_tree_opens_with_the_configured_scan_read_ahead() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(&config(dir.path())).expect("open");
    let default = lsm_tree::runtime_config::RuntimeConfig::DEFAULT_SCAN_READ_AHEAD;
    assert_eq!(engine.scan_read_ahead(), default);
    for (tree, bytes) in read_aheads(&engine) {
        assert_eq!(bytes, default, "{tree:?}");
    }
    drop(engine);

    let mut configured = config(dir.path());
    configured.scan_read_ahead_bytes = 64 * 1024;
    let engine = StorageEngine::open(&configured).expect("reopen");
    assert_eq!(engine.scan_read_ahead(), 64 * 1024);
    let trees = read_aheads(&engine);
    assert!(!trees.is_empty());
    for (tree, bytes) in trees {
        assert_eq!(bytes, 64 * 1024, "{tree:?}");
    }
}

/// A read-ahead set on the running store reaches every tree it has open, the
/// namespaces' included, and a namespace created afterwards opens its trees
/// with it rather than with the one the store was configured with.
#[test]
fn a_live_scan_read_ahead_reaches_open_trees_and_those_opened_later() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(&config(dir.path())).expect("open");
    let before = engine.create_namespace("before").expect("create namespace");
    // A namespace's trees open at its first use.
    engine.namespace_set(before).expect("open the namespace");

    engine.set_scan_read_ahead(0).expect("retune");
    assert_eq!(engine.scan_read_ahead(), 0);
    let trees = read_aheads(&engine);
    assert!(
        trees
            .iter()
            .any(|(tree, _)| tree.scope == Scope::Namespace(before)),
        "the namespace's trees are among the open ones"
    );
    for (tree, bytes) in &trees {
        assert_eq!(*bytes, 0, "{tree:?} kept its read-ahead");
    }

    let after = engine.create_namespace("after").expect("create namespace");
    engine.namespace_set(after).expect("open the namespace");
    let late: Vec<_> = read_aheads(&engine)
        .into_iter()
        .filter(|(tree, _)| tree.scope == Scope::Namespace(after))
        .collect();
    assert!(!late.is_empty(), "the new namespace's trees are open");
    for (tree, bytes) in late {
        assert_eq!(bytes, 0, "{tree:?} opened with the configured read-ahead");
    }
}

/// A scan reads the same rows whatever it reads ahead: with none, and with
/// the limit raised again on the running store.
#[test]
fn a_scan_returns_the_same_rows_at_any_read_ahead() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(&config(dir.path())).expect("open");
    for row in 0..2_000u32 {
        engine
            .put(
                Partition::Node,
                format!("node:1:{row:06}").as_bytes(),
                &row.to_le_bytes().repeat(64),
            )
            .expect("put");
    }
    engine.persist().expect("flush");
    let scan = |engine: &StorageEngine| -> Vec<(Vec<u8>, Vec<u8>)> {
        engine
            .prefix_scan(Partition::Node, b"node:1:")
            .expect("scan")
            .map(|row| {
                let (key, value) = row.into_inner().expect("row");
                (key.to_vec(), value.to_vec())
            })
            .collect()
    };
    let ahead = scan(&engine);
    assert_eq!(ahead.len(), 2_000);
    engine.set_scan_read_ahead(0).expect("no read-ahead");
    assert_eq!(scan(&engine), ahead, "without read-ahead");
    engine
        .set_scan_read_ahead(1 << 20)
        .expect("a megabyte ahead");
    assert_eq!(scan(&engine), ahead, "a megabyte ahead");
}

/// The block cache opens at its configured size and takes a new one on the
/// running store: shrunk, it holds no more than the new size when the call
/// returns, and what it let go is read from the tables again.
#[test]
fn the_block_cache_resizes_on_a_running_store() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut configured = config(dir.path());
    configured.block_cache_bytes = 32 << 20;
    let engine = StorageEngine::open(&configured).expect("open");
    assert_eq!(engine.block_cache_bytes().0, 32 << 20);

    // Tables of rows no codec shrinks, read back so the cache holds them.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut value = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect()
    };
    let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..512u32)
        .map(|row| (format!("node:1:{row:06}").into_bytes(), value(8 * 1024)))
        .collect();
    for (key, value) in &rows {
        engine.put(Partition::Node, key, value).expect("put");
    }
    engine.persist().expect("flush");
    for (key, value) in &rows {
        assert_eq!(
            engine.get(Partition::Node, key).expect("get").as_deref(),
            Some(value.as_slice())
        );
    }
    let (_, held) = engine.block_cache_bytes();
    assert!(held > 1 << 20, "the reads left {held} bytes in the cache");

    engine.set_block_cache_bytes(1 << 20);
    let (capacity, held) = engine.block_cache_bytes();
    assert_eq!(capacity, 1 << 20);
    assert!(held <= capacity, "{held} bytes held past {capacity}");
    for (key, value) in &rows {
        assert_eq!(
            engine.get(Partition::Node, key).expect("get").as_deref(),
            Some(value.as_slice()),
            "a row the cache let go"
        );
    }

    engine.set_block_cache_bytes(64 << 20);
    assert_eq!(engine.block_cache_bytes().0, 64 << 20);
}

/// Asking the devices for their schedulers again answers for every endpoint
/// and leaves the store writing and reading: the answer picks only how a
/// flush batches its syncs.
#[test]
fn refreshing_the_io_schedulers_answers_for_every_endpoint() {
    let hot = tempfile::tempdir().expect("tempdir");
    let cold = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "hot",
            hot.path(),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        ),
        EndpointConfig::new(
            "cold",
            cold.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Cold,
        ),
    ]);
    let engine = StorageEngine::open(&config).expect("open");
    engine.put(Partition::Node, b"node:1:a", b"v").expect("put");

    let answers = engine.refresh_io_schedulers();
    assert_eq!(
        answers
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>(),
        ["hot", "cold"]
    );
    // Asked twice, a device whose scheduler did not change answers the same.
    assert_eq!(engine.refresh_io_schedulers(), answers);

    engine.put(Partition::Node, b"node:1:b", b"w").expect("put");
    engine
        .persist()
        .expect("flush under the refreshed strategy");
    assert_eq!(
        engine
            .get(Partition::Node, b"node:1:a")
            .expect("get")
            .as_deref(),
        Some(&b"v"[..])
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:1:b")
            .expect("get")
            .as_deref(),
        Some(&b"w"[..])
    );
}
