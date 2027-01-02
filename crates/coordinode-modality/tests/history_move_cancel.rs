//! A move of one long history to another layout stops wherever it is when
//! the statement is cancelled, and moves whole afterwards.

#![allow(clippy::unwrap_used)]

use std::cell::Cell;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
use coordinode_core::graph::node::{NodeId, NodeRecord, VersionBounds};
use coordinode_core::graph::node_history::HistoryLayout;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{LocalNodeStore, NodeStore as _, StoreError, VersionState};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::{CommitContext, Transaction};
use coordinode_storage::error::StorageError;

const VERSIONS: i64 = 3000;

thread_local! {
    /// Checks left before the statement of this thread is cancelled.
    static CHECKS_LEFT: Cell<u64> = const { Cell::new(0) };
}

/// A clock every check of the budget reads: it passes the deadline of 1 when
/// the checks left run out, so a stop lands on a chosen check.
fn counted_check() -> u64 {
    CHECKS_LEFT.with(|left| match left.get() {
        0 => 1,
        more => {
            left.set(more - 1);
            0
        }
    })
}

struct Store {
    engine: StorageEngine,
    oracle: Arc<TimestampOracle>,
    _dir: tempfile::TempDir,
}

impl Store {
    fn begin(&self) -> Transaction<'_> {
        Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next())
    }

    fn commit(&self, txn: &mut Transaction<'_>) {
        txn.commit(&CommitContext {
            write_concern: &WriteConcern::majority(),
            pipeline: None,
            id_gen: None,
        })
        .unwrap();
    }

    /// What the history knew at `at`: each version's valid start and record.
    fn known_at(&self, id: NodeId, at: Timestamp) -> Vec<(i64, Vec<u8>)> {
        let budget = QueryBudget::new(u64::MAX);
        let mut known = Vec::new();
        LocalNodeStore::versions_known_at::<StoreError>(
            &self.engine,
            0,
            id,
            at,
            &budget,
            |valid_from, _, record| {
                known.push((valid_from, record.to_vec()));
                Ok(())
            },
        )
        .unwrap();
        known
    }
}

/// A store with one node of [`VERSIONS`] versions, its history in records of
/// their own.
fn open(id: NodeId) -> Store {
    let dir = tempfile::tempdir().unwrap();
    let oracle = Arc::new(TimestampOracle::new());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).unwrap();
    let store = Store {
        engine,
        oracle,
        _dir: dir,
    };
    let mut txn = store.begin();
    for from in 0..VERSIONS {
        let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
        record.set(1, Value::Int(from));
        let state = VersionState::new(&record, VersionBounds::default());
        LocalNodeStore
            .put_temporal(&mut txn, 0, id, from, state, HistoryLayout::Time)
            .unwrap();
    }
    store.commit(&mut txn);
    store
}

fn stop_of(e: &StoreError) -> Option<BudgetStop> {
    match e {
        StoreError::Budget(stop) | StoreError::Storage(StorageError::Budget(stop)) => Some(*stop),
        _ => None,
    }
}

/// The move is stopped at each check of it in turn: while the history is
/// read, and while it is regrouped, encoded and staged. Nothing of a stopped
/// move is seen, and the move made whole afterwards moves every version and
/// changes no answer. Bug prevented: past the read of a long history nothing
/// looked at the cancellation until the whole of it was rewritten.
#[test]
fn a_long_history_stops_moving_at_any_point_of_the_move() {
    let id = NodeId::from_raw(1);
    let store = open(id);
    let at = store.oracle.next();
    let before = store.known_at(id, at);
    assert_eq!(before.len(), VERSIONS as usize);

    let mut stopped_staging = 0;
    let mut checks = 0;
    loop {
        CHECKS_LEFT.with(|left| left.set(checks));
        let budget = Arc::new(QueryBudget::new(1 << 30).with_deadline(1, counted_check));
        let mut txn = store.begin();
        txn.charge_writes_to(Some(Arc::clone(&budget)));
        match LocalNodeStore::relayout_history(&mut txn, 0, id, HistoryLayout::Entity) {
            Ok(moved) => {
                assert_eq!(moved, VERSIONS as usize);
                break;
            }
            Err(e) => assert_eq!(stop_of(&e), Some(BudgetStop::Deadline), "{e:?}"),
        }
        // What the move held itself is given back; what it staged is not.
        if budget.memory_used() > 0 {
            stopped_staging += 1;
        }
        checks += 1;
        assert!(checks < 1000, "the move never ends");
    }
    assert!(
        stopped_staging >= 3,
        "{stopped_staging} of {checks} stops came while the move was staged"
    );
    assert_eq!(
        store.known_at(id, at),
        before,
        "a stopped move left a trace"
    );

    // A cancellation stops it as a deadline does.
    let flag = CancelFlag::new();
    flag.cancel();
    let mut txn = store.begin();
    txn.charge_writes_to(Some(Arc::new(QueryBudget::new(1 << 30).with_cancel(flag))));
    let refused = LocalNodeStore::relayout_history(&mut txn, 0, id, HistoryLayout::Entity);
    let refused = refused.unwrap_err();
    assert_eq!(
        stop_of(&refused),
        Some(BudgetStop::Cancelled),
        "{refused:?}"
    );
    drop(txn);

    let mut txn = store.begin();
    let moved = LocalNodeStore::relayout_history(&mut txn, 0, id, HistoryLayout::Entity).unwrap();
    assert_eq!(moved, VERSIONS as usize);
    store.commit(&mut txn);
    assert_eq!(store.known_at(id, at), before);
    let mut txn = store.begin();
    assert_eq!(
        LocalNodeStore::relayout_history(&mut txn, 0, id, HistoryLayout::Entity).unwrap(),
        0,
        "nothing is left to move"
    );
}
