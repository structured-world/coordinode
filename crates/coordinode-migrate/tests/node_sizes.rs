//! `coordinode-migrate --node-sizes`, run as an operator runs it.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::Output;
use std::sync::Arc;

use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key, encode_temporal_node_key};
use coordinode_core::graph::node_history::{NODE_COPY_TAG, NodeCopy};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

type Row = (Partition, Vec<u8>, Vec<u8>);

/// A record without labels whose one value takes `kib` KiB. The rest of it is
/// far below what the command rounds to.
fn record(kib: usize) -> NodeRecord {
    let mut record = NodeRecord::with_labels(Vec::new());
    record
        .props
        .insert(1, Value::String("x".repeat(kib * 1024)));
    record
}

fn encoded(kib: usize) -> Vec<u8> {
    record(kib).to_msgpack().expect("encode a record")
}

/// A copy of a temporal node's state of `kib` KiB.
fn copy(kib: usize) -> Vec<u8> {
    NodeCopy {
        from: Some(0),
        until: None,
        base: 0,
        revision: 1,
        record: encoded(kib),
    }
    .encode()
}

fn node(id: u64) -> Vec<u8> {
    encode_node_key(1, NodeId::from_raw(id))
}

fn version(id: u64) -> Vec<u8> {
    encode_temporal_node_key(1, NodeId::from_raw(id), 0)
}

/// A stopped store that holds `rows`.
fn store(rows: &[Row]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine =
        StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new())).expect("open");
    for (part, key, value) in rows {
        engine.put(*part, key, value).expect("put");
    }
    engine.persist().expect("persist");
    drop(engine);
    dir
}

fn run(dir: &std::path::Path) -> Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_coordinode-migrate"))
        .args(["--node-sizes", "--data"])
        .arg(dir)
        .output()
        .expect("run the command")
}

/// Every ordinary node is counted once, and the copy of a temporal one is
/// reported apart, with its bytes; the node's version in the history is in
/// neither total. Each kind has a size of its own, so bytes lost or counted
/// under another kind change a line. Bug prevented: the copy was decoded as an
/// ordinary record, and the command failed on any store that keeps one.
#[test]
fn a_copy_of_a_temporal_node_is_reported_apart() {
    let dir = store(&[
        (Partition::Node, node(1), encoded(3)),
        (Partition::Node, node(2), encoded(5)),
        (Partition::Node, node(7), copy(11)),
        (Partition::NodeHistory, version(7), encoded(23)),
    ]);
    let out = run(dir.path());
    let printed = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{out:?}");
    for line in [
        "  : 2, 8.0, 5.0",
        "current node records: 8.0 KiB",
        "copies of temporal nodes: 1, 11.0 KiB",
    ] {
        assert!(
            printed.lines().any(|printed| printed == line),
            "{line:?} is not in:\n{printed}"
        );
    }
}

/// The other direction: what is no node's record fails the command, which
/// names its key and gives no totals. A value that only begins as a copy does
/// is a damaged record, not a copy, and a key of another form belongs to no
/// node there. No store here keeps a whole copy, which could stop the command
/// before it comes to the row meant.
#[test]
fn a_row_that_is_no_node_record_fails_the_command_by_name() {
    let damaged_header = vec![NODE_COPY_TAG, 1, 0b100];
    for (case, key, value) in [
        ("damaged record", node(9), vec![0xFF, 0x01]),
        ("damaged header", node(9), damaged_header),
        ("a version's key", version(9), encoded(1)),
        ("a cut key", b"node:cut".to_vec(), encoded(1)),
    ] {
        let dir = store(&[
            (Partition::Node, node(1), encoded(3)),
            (Partition::Node, key.clone(), value),
        ]);
        let out = run(dir.path());
        assert!(!out.status.success(), "{case}: {out:?}");
        let told = String::from_utf8_lossy(&out.stderr);
        let named = key.escape_ascii().to_string();
        assert!(told.contains(&named), "{case}: {named} is not in {told}");
        assert!(out.stdout.is_empty(), "{case}: totals were given");
    }
}
