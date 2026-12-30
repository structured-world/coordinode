use std::time::Duration;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use tempfile::TempDir;

use super::AppliedEvent;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;

fn engine(dir: &TempDir) -> StorageEngine {
    StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open")
}

fn put(partition: PartitionId, key: &[u8]) -> Mutation {
    Mutation::Put {
        partition,
        key: key.to_vec(),
        value: b"v".to_vec(),
    }
}

/// The unit of `mutations` in the store's namespace, as the log carries it.
fn unit<const N: usize>(mutations: [Mutation; N]) -> Vec<Mutation> {
    crate::engine::scope::store_unit(mutations)
}

const NO_WAIT: Option<Duration> = Some(Duration::from_millis(0));

/// Closing history wakes idle consumers of every partition after the bound
/// is visible, without inventing changed keys or repeatedly queueing the
/// same bound. Otherwise a folded index stays stale until another data write.
#[test]
fn a_closed_bound_notifies_partitions_without_changed_keys() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let node = engine.subscribe_applied_retained(Partition::Node, 4);
    let edge = engine.subscribe_applied_retained(Partition::EdgeProp, 4);
    let (record, at) = engine
        .closure_record(200, 2, false)
        .expect("plan")
        .expect("a bound changes the record");
    assert_eq!(at, 199);
    engine
        .apply_raft_proposal(&record, at, 2, 0, |_| false)
        .expect("persist the bound");
    assert!(node.try_next().is_none());
    assert!(edge.try_next().is_none());
    engine.raise_closure_frontier(200, 2).expect("install");
    for sub in [&node, &edge] {
        let Some(AppliedEvent::Keys {
            seq,
            index,
            commit_ts,
            keys,
        }) = sub.try_next()
        else {
            panic!("the closure did not wake a partition's consumer");
        };
        assert_eq!(
            engine.closure_frontier(),
            200,
            "notification preceded publication"
        );
        assert_eq!((seq, index, commit_ts), (1, 2, 199));
        assert!(keys.is_empty(), "a closure is not a data mutation");
        assert_eq!(sub.position().delivered(), seq);
        sub.position().release(seq);
    }
    engine.raise_closure_frontier(200, 2).expect("install");
    engine.raise_closure_frontier(150, 1).expect("install");
    assert_eq!(engine.closure_frontier(), 200);
    assert!(node.try_next().is_none());
    assert!(edge.try_next().is_none());
}

/// A subscription to changes is not woken by a closed bound that changed none
/// of its keys, while one following the bound beside it still is; a real
/// change and a replacement still reach it, the change readable in the store
/// as it is handed out. Before, every rise of the bound woke the registry and
/// schema watchers only for them to find nothing changed.
#[test]
fn a_changes_subscription_skips_a_closed_bound_without_keys() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let changes = engine.subscribe_applied_changes(Partition::Node, 4);
    let bounds = engine.subscribe_applied(Partition::Node, 4);
    let (record, at) = engine
        .closure_record(200, 2, false)
        .expect("plan")
        .expect("a bound changes the record");
    engine
        .apply_raft_proposal(&record, at, 2, 0, |_| false)
        .expect("persist the bound");
    engine.raise_closure_frontier(200, 2).expect("install");
    assert_eq!(engine.closure_frontier(), 200);
    assert!(
        matches!(bounds.try_next(), Some(AppliedEvent::Keys { index: 2, ref keys, .. }) if keys.is_empty()),
        "a subscription following the bound is told it rose"
    );
    assert_eq!(changes.try_next(), None, "the bound changed no key");
    assert_eq!(changes.position().staged(), 0, "nothing was staged for it");

    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"a")]), 210, 3, 0, |_| false)
        .expect("apply");
    let Some(AppliedEvent::Keys {
        seq, index, keys, ..
    }) = changes.try_next()
    else {
        panic!("a real change did not reach the subscription");
    };
    assert_eq!((seq, index), (1, 3));
    assert_eq!(&keys[..], &[b"a".to_vec()]);
    assert_eq!(
        engine.get(Partition::Node, b"a").expect("read").as_deref(),
        Some(&b"v"[..]),
        "the change is readable once handed out, with no later bound"
    );

    engine
        .apply_raft_proposal(
            &unit([Mutation::RemoveRange {
                partition: PartitionId::Node,
                start: b"a".to_vec(),
                end: b"z".to_vec(),
            }]),
            220,
            4,
            0,
            |_| false,
        )
        .expect("apply");
    assert_eq!(changes.try_next(), Some(AppliedEvent::Replaced));
    assert_eq!(changes.try_next(), None);
}

/// A subscriber waiting with no deadline sleeps until an entry applies, and
/// takes that entry.
#[test]
fn a_waiting_subscriber_wakes_on_an_apply() {
    let dir = TempDir::new().expect("tempdir");
    let engine = std::sync::Arc::new(engine(&dir));
    let sub = engine.subscribe_applied(Partition::Node, 16);

    let waiter = std::thread::spawn(move || sub.next(None));
    std::thread::sleep(Duration::from_millis(50));
    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"a")]), 11, 1, 0, |_| false)
        .expect("apply");

    assert!(matches!(
        waiter.join().expect("waiter"),
        Some(AppliedEvent::Keys { index: 1, .. })
    ));
}

/// Events are numbered from 1 in the order they are offered, a dropped one
/// takes its number too, and the position reports the last number offered:
/// a consumer that folded up to that number covers every entry in the store.
#[test]
fn events_are_numbered_and_the_position_counts_dropped_ones() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 1);
    let position = sub.position();
    assert_eq!(position.delivered(), 0);

    for (i, key) in [b"a", b"b", b"c"].into_iter().enumerate() {
        let index = i as u64 + 1;
        engine
            .apply_raft_proposal(
                &unit([put(PartitionId::Node, key)]),
                10 + index,
                index,
                0,
                |_| false,
            )
            .expect("apply");
    }
    // A queue of one held the first event; the next two were dropped.
    assert_eq!(position.delivered(), 3);
    assert_eq!(
        sub.try_next(),
        Some(AppliedEvent::Replaced),
        "the drop is reported before the queued events"
    );
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys {
            seq: 1,
            index: 1,
            ..
        })
    ));

    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"d")]), 20, 4, 0, |_| false)
        .expect("apply");
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys {
            seq: 4,
            index: 4,
            ..
        })
    ));
    assert_eq!(position.delivered(), 4);
}

/// A stop ends a wait that has no deadline, and every later wait returns at
/// once: the consumer's shutdown never waits for an apply.
#[test]
fn a_stop_ends_a_wait_without_deadline() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);
    let stop = sub.stopper();

    let waiter = std::thread::spawn(move || {
        let first = sub.next(None);
        (first, sub.next(None))
    });
    std::thread::sleep(Duration::from_millis(50));
    stop.stop();

    assert_eq!(waiter.join().expect("waiter"), (None, None));
}

/// A nudge ends one wait that has no deadline, and the consumer keeps
/// receiving the events applied after it: it wakes for work the events do
/// not carry without losing its subscription.
#[test]
fn a_nudge_ends_one_wait_and_events_keep_coming() {
    let dir = TempDir::new().expect("tempdir");
    let engine = std::sync::Arc::new(engine(&dir));
    let sub = engine.subscribe_applied(Partition::Node, 16);
    let nudge = sub.nudger();

    let waiter = std::thread::spawn(move || {
        let nudged = sub.next(None);
        let next = sub.next(Some(Duration::from_secs(10)));
        (nudged, next)
    });
    std::thread::sleep(Duration::from_millis(50));
    nudge.nudge();
    std::thread::sleep(Duration::from_millis(50));
    engine
        .apply_proposal_at(&unit([put(PartitionId::Node, b"after")]), 0)
        .expect("apply");

    let (nudged, next) = waiter.join().expect("waiter");
    assert_eq!(nudged, None, "the nudge ends the wait");
    assert!(
        matches!(next, Some(AppliedEvent::Keys { ref keys, .. }) if keys.as_ref() == [b"after".to_vec()]),
        "{next:?}"
    );
}

/// While an event is queued a wait hands it out and leaves the nudge where
/// it is; the consumer takes it itself, once, and the next wait does not
/// answer for it again.
#[test]
fn a_nudge_is_taken_while_events_are_queued() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);
    assert!(!sub.take_nudge(), "none was given");

    for key in [b"first".as_slice(), b"second"] {
        engine
            .apply_proposal_at(&unit([put(PartitionId::Node, key)]), 0)
            .expect("apply");
    }
    sub.nudger().nudge();
    assert!(sub.next(None).is_some(), "the event comes before the nudge");
    assert!(sub.take_nudge(), "the nudge is still there");
    assert!(!sub.take_nudge(), "and is taken once");
    assert!(sub.next(None).is_some(), "the events stay");
}

/// An applied entry reaches the subscriber with its index, its commit
/// timestamp and the keys it wrote in the subscribed partition, and nothing
/// of the partitions the subscriber does not follow.
#[test]
fn an_applied_entry_reports_its_keys_in_the_partition() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);

    engine
        .apply_raft_proposal(
            &unit([
                put(PartitionId::Node, b"a"),
                put(PartitionId::EdgeProp, b"elsewhere"),
                Mutation::Delete {
                    partition: PartitionId::Node,
                    key: b"b".to_vec(),
                },
            ]),
            42,
            7,
            0,
            |_| false,
        )
        .expect("apply");
    engine
        .apply_raft_proposal(&unit([put(PartitionId::EdgeProp, b"x")]), 43, 8, 0, |_| {
            false
        })
        .expect("apply");

    assert_eq!(
        sub.next(NO_WAIT),
        Some(AppliedEvent::Keys {
            seq: 1,
            index: 7,
            commit_ts: 42,
            keys: vec![b"a".to_vec(), b"b".to_vec()].into(),
        })
    );
    assert_eq!(sub.try_next(), None, "entry 8 wrote nothing in Node");
}

/// What a partition the entry skips (because it already holds it) receives
/// is not reported: the entry did not write there.
#[test]
fn a_skipped_partition_reports_nothing() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);

    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"a")]), 5, 1, 0, |tree| {
            tree.partition() == Some(Partition::Node)
        })
        .expect("apply");

    assert_eq!(sub.try_next(), None);
}

/// Only the Raft applies are reported: a write outside them is not an entry
/// of the log.
#[test]
fn a_write_outside_the_applies_is_not_reported() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);

    engine.put(Partition::Node, b"a", b"v").expect("put");

    assert_eq!(sub.try_next(), None);
}

/// A range removed from the partition cannot be listed key by key.
#[test]
fn a_range_removed_reports_the_partition_replaced() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);

    engine
        .apply_raft_proposal(
            &unit([Mutation::RemoveRange {
                partition: PartitionId::Node,
                start: b"a".to_vec(),
                end: b"z".to_vec(),
            }]),
            9,
            3,
            0,
            |_| false,
        )
        .expect("apply");

    assert_eq!(sub.next(NO_WAIT), Some(AppliedEvent::Replaced));
}

/// A snapshot installed in place of the applies replaces every partition;
/// a partition rebuilt from a peer or a checkpoint replaces that one only.
#[test]
fn a_snapshot_or_a_rebuilt_partition_reports_the_partition_replaced() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let node = engine.subscribe_applied(Partition::Node, 16);
    let edges = engine.subscribe_applied(Partition::EdgeProp, 16);

    engine.reset_raft_coverage(10, &[]).expect("reset");
    assert_eq!(node.next(NO_WAIT), Some(AppliedEvent::Replaced));
    assert_eq!(edges.next(NO_WAIT), Some(AppliedEvent::Replaced));

    let repair = engine
        .begin_partition_rebuild(Partition::Node, &Vec::new())
        .expect("begin");
    engine.finish_raft_rebuild(repair, 10, &[]).expect("finish");
    assert_eq!(node.next(NO_WAIT), Some(AppliedEvent::Replaced));
    assert_eq!(edges.try_next(), None, "EdgeProp was not rebuilt");
}

/// The applies never wait on a subscriber: a full queue drops the event and
/// the subscriber is told once to read the store afresh, then receives what
/// was queued and what comes after.
#[test]
fn a_full_queue_is_reported_as_replaced_without_blocking_the_applies() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 1);

    for index in 1..=3u64 {
        engine
            .apply_raft_proposal(
                &unit([put(PartitionId::Node, b"k")]),
                index,
                index,
                0,
                |_| false,
            )
            .expect("apply never waits on the subscriber");
    }

    assert_eq!(sub.next(NO_WAIT), Some(AppliedEvent::Replaced));
    assert!(matches!(
        sub.next(NO_WAIT),
        Some(AppliedEvent::Keys { index: 1, .. })
    ));
    assert_eq!(sub.try_next(), None);

    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"k")]), 4, 4, 0, |_| false)
        .expect("apply");
    assert!(matches!(
        sub.next(NO_WAIT),
        Some(AppliedEvent::Keys { index: 4, .. })
    ));
}

fn pending_keys(position: &super::AppliedPosition) -> Option<Vec<Vec<u8>>> {
    match position.pending() {
        super::PendingKeys::Known(events) => Some(
            events
                .iter()
                .flat_map(|keys| keys.iter().cloned())
                .collect(),
        ),
        super::PendingKeys::Unknown => None,
    }
}

/// A retained subscription keeps every event it handed out until the
/// consumer releases it: a reader sees the keys of the events taken but not
/// yet folded as well as those still queued, and a release drops only what
/// it covers.
#[test]
fn a_retained_subscription_reports_unreleased_keys() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied_retained(Partition::Node, 16);
    let position = sub.position();

    for (index, key) in [(1u64, b"a"), (2, b"b"), (3, b"c")] {
        engine
            .apply_raft_proposal(
                &unit([put(PartitionId::Node, key)]),
                10 + index,
                index,
                0,
                |_| false,
            )
            .expect("apply");
    }
    let all = || Some(vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]);
    assert_eq!(pending_keys(&position), all(), "nothing taken yet");

    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys { seq: 1, .. })
    ));
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys { seq: 2, .. })
    ));
    assert_eq!(
        pending_keys(&position),
        all(),
        "taken but not folded is still pending"
    );

    position.release(1);
    assert_eq!(
        pending_keys(&position),
        Some(vec![b"b".to_vec(), b"c".to_vec()])
    );
    // Event 3 is not handed out yet: releasing past it keeps it for the
    // consumer, which takes it next.
    position.release(3);
    assert_eq!(pending_keys(&position), Some(vec![b"c".to_vec()]));
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys { seq: 3, .. })
    ));
    position.release(3);
    assert_eq!(pending_keys(&position), Some(Vec::new()));
}

/// An entry's keys are pending for a reader from before the entry is in the
/// store: a reader that already sees the write must also be told the index
/// may not hold it, or an index search drops the node from its answer.
/// Meanwhile the consumer is not handed the entry, which would let it fold
/// the store before the write is there.
#[test]
fn an_entry_is_pending_before_a_reader_can_see_it() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU8, Ordering};

    let dir = TempDir::new().expect("tempdir");
    let engine = Arc::new(engine(&dir));
    let sub = engine.subscribe_applied_retained(Partition::Node, 16);
    let position = sub.position();
    // 1: the write was visible; 2: and its key was pending; 4: and the
    // consumer could take nothing yet.
    let seen = Arc::new(AtomicU8::new(0));
    {
        let weak = Arc::downgrade(&engine);
        let seen = Arc::clone(&seen);
        let position = position.clone();
        engine.pause_applies_after_write(Arc::new(move || {
            let Some(engine) = weak.upgrade() else { return };
            if engine.get(Partition::Node, b"k").ok().flatten().is_some() {
                seen.fetch_or(1, Ordering::SeqCst);
            }
            if pending_keys(&position).is_some_and(|keys| keys.contains(&b"k".to_vec())) {
                seen.fetch_or(2, Ordering::SeqCst);
            }
            if position.delivered() == 0 {
                seen.fetch_or(4, Ordering::SeqCst);
            }
        }));
    }
    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"k")]), 11, 1, 0, |_| false)
        .expect("apply");
    assert_eq!(
        seen.load(Ordering::SeqCst),
        1 | 2 | 4,
        "visible, pending, not delivered"
    );
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys { seq: 1, .. })
    ));
}

/// Passes every pause straight through; marks the store as a Raft member.
struct OpenFence;

impl crate::engine::core::RaftApplyFence for OpenFence {
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(
            &mut crate::engine::core::RaftApplyState,
            &[u8],
        ) -> crate::error::StorageResult<()>,
    ) -> crate::error::StorageResult<()> {
        work(&mut crate::engine::core::RaftApplyState::new(0), &[])
    }
}

/// A read that already sees a Raft entry's write gets a causal receipt that
/// covers the entry's commit, even while the apply has not finished: a later
/// read carrying a lower receipt could be served by a member that has not
/// applied the entry and miss what the first read returned. A commit that is
/// only admitted here, not yet in the log, never raises the receipt.
#[test]
fn a_receipt_covers_a_raft_write_a_read_already_sees() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    const NOT_SEEN: u64 = u64::MAX;
    let dir = TempDir::new().expect("tempdir");
    let engine = Arc::new(engine(&dir));
    engine.register_raft_fence(Arc::new(OpenFence));
    let (admitted_ts, _admission) = engine
        .pending_commits()
        .admit_allocated(|| 20, Vec::new(), Vec::new(), None)
        .expect("admit");
    let receipt_when_seen = Arc::new(AtomicU64::new(NOT_SEEN));
    {
        let weak = Arc::downgrade(&engine);
        let receipt_when_seen = Arc::clone(&receipt_when_seen);
        engine.pause_applies_after_write(Arc::new(move || {
            let Some(engine) = weak.upgrade() else { return };
            if engine.get(Partition::Node, b"k").ok().flatten().is_some() {
                let receipt = engine.observed_commit_ceiling(11).expect("a Raft store");
                receipt_when_seen.store(receipt, Ordering::SeqCst);
            }
        }));
    }
    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"k")]), 11, 1, 0, |_| false)
        .expect("apply");
    let seen = receipt_when_seen.load(Ordering::SeqCst);
    assert_ne!(seen, NOT_SEEN, "the hook read the write");
    assert!(
        seen >= 11,
        "a read that saw the commit at 11 got the receipt {seen}"
    );
    let after = engine.observed_commit_ceiling(30).expect("a Raft store");
    assert!(
        after < admitted_ts,
        "the admitted, unlogged commit at {admitted_ts} raised the receipt to {after}"
    );
}

/// Unreleased events count toward the capacity, and an event dropped for
/// lack of room makes the pending keys unknown until the consumer releases
/// past it, as it does once a rebuild from the store covers it.
#[test]
fn a_dropped_event_makes_the_pending_keys_unknown_until_released() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied_retained(Partition::Node, 1);
    let position = sub.position();

    for (index, key) in [(1u64, b"a"), (2, b"b")] {
        engine
            .apply_raft_proposal(
                &unit([put(PartitionId::Node, key)]),
                10 + index,
                index,
                0,
                |_| false,
            )
            .expect("apply");
    }
    assert_eq!(pending_keys(&position), None, "event 2 was dropped");
    assert_eq!(sub.try_next(), Some(AppliedEvent::Replaced));
    // The rebuild the consumer answers with reads every event offered.
    let covered = position.delivered();
    assert!(matches!(
        sub.try_next(),
        Some(AppliedEvent::Keys { seq: 1, .. })
    ));
    position.release(covered);
    assert_eq!(pending_keys(&position), Some(Vec::new()));
}

/// A partition replaced wholesale leaves the pending keys unknown until the
/// consumer's rebuild covers the replacement.
#[test]
fn a_replacement_makes_the_pending_keys_unknown_until_released() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied_retained(Partition::Node, 16);
    let position = sub.position();

    engine.reset_raft_coverage(10, &[]).expect("reset");
    assert_eq!(pending_keys(&position), None);
    assert_eq!(sub.try_next(), Some(AppliedEvent::Replaced));
    position.release(position.delivered());
    assert_eq!(pending_keys(&position), Some(Vec::new()));
}

/// A dropped subscription stops receiving, and the applies go back to one
/// load and no work.
#[test]
fn a_dropped_subscription_is_forgotten() {
    let dir = TempDir::new().expect("tempdir");
    let engine = engine(&dir);
    let sub = engine.subscribe_applied(Partition::Node, 16);
    drop(sub);
    assert_eq!(engine.applied_subscriptions(), 0);
    engine
        .apply_raft_proposal(&unit([put(PartitionId::Node, b"a")]), 1, 1, 0, |_| false)
        .expect("apply with no subscriber");
}
