//! What a statement's write gives back when the statement replaces it.

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_core::budget::QueryBudget;
use std::sync::Arc;

/// A value replaced by a small one is room for whichever operator of the
/// statement needs it next. Bug prevented: the room of the value freed stayed
/// charged, and an operator after the write was refused memory nobody held.
#[test]
fn a_replaced_value_is_room_for_the_next_operator() {
    const MIB: u64 = 1 << 20;
    let dir = tempfile::TempDir::new().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).unwrap();
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    let budget = Arc::new(QueryBudget::new(3 * MIB / 2));
    txn.charge_writes_to(Some(Arc::clone(&budget)));

    txn.put(Partition::Schema, b"key", &vec![1; MIB as usize])
        .unwrap();
    assert!(budget.reserve(MIB).is_err(), "the value is held");
    txn.put(Partition::Schema, b"key", &[2; 64]).unwrap();
    let next = budget.reserve(MIB);
    assert!(next.is_ok(), "{} bytes still held", budget.memory_used());
}
