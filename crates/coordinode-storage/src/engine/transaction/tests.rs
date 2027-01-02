use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_core::graph::edge::PostingList;
use std::sync::Arc;
use tempfile::TempDir;

/// Bytes one slot of the staged adjacency operands takes.
const STAGED_ADJ: usize = core::mem::size_of::<(Vec<u8>, AdjOp)>();
/// Slots of the first allocation of such a list.
const FIRST_SLOTS: usize = 4;

/// Bytes the first node of the staged node deltas takes.
fn first_delta_node() -> usize {
    TreeRoom::default().growth::<Vec<u8>, Vec<u8>>(0)
}

/// The staged node deltas, each with its record's key.
fn deltas_of(txn: &Transaction<'_>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let deltas = txn.node_deltas().iter();
    deltas.map(|(k, op)| (k.to_vec(), op.to_vec())).collect()
}

/// Bytes the first node of the write buffer takes, and of the stamped records.
fn first_nodes() -> (usize, usize) {
    (
        TreeRoom::default().growth::<StagedKey, Option<Vec<u8>>>(0),
        TreeRoom::default().growth::<StagedKey, Vec<u8>>(0),
    )
}

fn durable(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn test_engine() -> (Arc<StorageEngine>, Arc<TimestampOracle>, TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let config = durable(&dir);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    (engine, oracle, dir)
}

fn mvcc_txn<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
    let snap = engine.snapshot();
    Transaction::new(engine, Some(oracle), Timestamp::from_raw(snap), Some(snap))
}

/// What a view shows of a key is from a commit in flight when the view was
/// taken only once that commit landed below it, and only for the keys it
/// wrote; a view with nothing in flight below it has none, whatever is
/// written later.
#[test]
fn a_commit_that_was_in_flight_below_the_view_is_told_by_its_keys() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};

    let dir = TempDir::new().expect("dir");
    let oracle = Arc::new(TimestampOracle::new());
    // With a journal, as a commit is applied only once it is logged.
    let engine = StorageEngine::open_embedded(&durable(&dir), Arc::clone(&oracle)).expect("open");
    for key in [b"moved", b"still"] {
        engine.put(Partition::Node, key, b"1").expect("put");
    }
    let whole = mvcc_txn(&engine, &oracle);
    let pending = engine.pending_commits();
    let (stamped, held) = pending.admit_direct(|| oracle.next().as_raw());
    let view = oracle.next();
    let txn = Transaction::new(&engine, Some(oracle.as_ref()), view, Some(view.as_raw()));
    let in_flight = |txn: &Transaction<'_>, key: &[u8]| {
        txn.written_in_flight(Partition::Node, key).expect("read")
    };
    assert!(!in_flight(&txn, b"moved"), "it has not landed");

    let unit = crate::engine::scope::store_unit(vec![Mutation::Put {
        partition: PartitionId::Node,
        key: b"moved".to_vec(),
        value: b"2".to_vec(),
    }]);
    engine
        .commit_logged(&unit, stamped, Journal::Cache)
        .expect("land");
    drop(held);
    assert!(in_flight(&txn, b"moved"));
    assert!(!in_flight(&txn, b"still"), "not a key of that commit");
    assert!(!in_flight(&whole, b"moved"), "past that view");
}

/// Without writes of its own to tell the keys apart by, a transaction reads a
/// batch as its snapshot does: with the same answers, in the order of the
/// keys and once for each, one asked again included, and with no more memory.
/// Either is refused, before it hands a value over, a limit one byte short of
/// what it takes. Bugs prevented: every read listed its keys once more; the
/// lists the tree keeps for the keys were not paid for.
#[test]
fn a_transaction_that_wrote_nothing_reads_a_batch_as_its_snapshot_does() {
    use coordinode_core::budget::QueryBudget;

    let (engine, oracle, _dir) = test_engine();
    for key in [b"a", b"b"] {
        engine
            .put(Partition::Node, key, b"stored")
            .expect("a stored row");
    }
    let snapshot = engine.snapshot();
    let read_at = Timestamp::from_raw(engine.snapshot());
    let txn = Transaction::new(&engine, Some(&oracle), read_at, Some(snapshot));
    type Seen = Vec<(usize, Option<Vec<u8>>)>;
    let in_txn = |keys: &[&[u8]], budget: &QueryBudget, seen: &mut Seen| {
        txn.multi_read_untracked_each(Partition::Node, keys, Some(budget), |slot, value| {
            seen.push((slot, value.map(<[u8]>::to_vec)));
            Ok::<(), StorageError>(())
        })
    };
    let direct = |keys: &[&[u8]], budget: &QueryBudget, seen: &mut Seen| {
        let part = Partition::Node;
        engine.snapshot_multi_get_each(&snapshot, part, keys, Some(budget), |slot, value| {
            seen.push((slot, value.map(|value| value.as_bytes().to_vec())));
            Ok::<(), StorageError>(())
        })
    };
    let stored = || Some(b"stored".to_vec());
    let batches: [(&[&[u8]], Seen); 3] = [
        (&[], vec![]),
        // Looked up on its own, and as a batch.
        (&[b"b"], vec![(0, stored())]),
        (
            &[b"b", b"absent", b"a", b"b"],
            vec![(0, stored()), (1, None), (2, stored()), (3, stored())],
        ),
    ];
    for (keys, expected) in batches {
        let ample = [(); 2].map(|()| QueryBudget::new(u64::MAX));
        let mut seen = [Seen::new(), Seen::new()];
        in_txn(keys, &ample[0], &mut seen[0]).expect("in the transaction");
        direct(keys, &ample[1], &mut seen[1]).expect("directly");
        assert_eq!(seen, [expected.clone(), expected]);
        let [taken, needed] = ample.map(|budget| budget.memory_peak());
        assert_eq!(taken, needed, "{} keys", keys.len());
        let answers = keys.len() * core::mem::size_of::<Option<lsm_tree::UserValue>>();
        assert!(needed >= answers as u64, "{needed} of {answers} bytes paid");
        if keys.is_empty() {
            continue;
        }
        for read in [
            &in_txn as &dyn Fn(&[&[u8]], &QueryBudget, &mut Seen) -> Result<(), StorageError>,
            &direct,
        ] {
            let short = QueryBudget::new(needed - 1);
            let mut seen = Seen::new();
            let refused = read(keys, &short, &mut seen);
            assert!(
                matches!(refused, Err(StorageError::Budget(_))),
                "{refused:?}"
            );
            assert_eq!((seen.len(), short.memory_used()), (0, 0));
        }
    }
}

/// A batched read hands over each key once and in their order, the
/// transaction's own writes and removals among them, with or without a
/// snapshot, and has charged all it
/// needs by the first one: a reader that then takes the rest of the limit
/// refuses nothing. Bug prevented: own writes handed over before the store
/// was read, whose lists the limit then had no room for.
#[test]
fn a_batched_read_charges_nothing_once_it_handed_a_value_over() {
    use coordinode_core::budget::QueryBudget;

    let (engine, oracle, _dir) = test_engine();
    for key in [b"a", b"b", b"c"] {
        engine
            .put(Partition::Node, key, b"stored")
            .expect("a stored row");
    }
    let snapshot = engine.snapshot();
    for snapshot in [Some(snapshot), None] {
        let read_at = Timestamp::from_raw(engine.snapshot());
        let mut txn = Transaction::new(&engine, Some(&oracle), read_at, snapshot);
        txn.put(Partition::Node, b"b", b"own").expect("own write");
        txn.delete(Partition::Node, b"c").expect("own removal");

        let budget = QueryBudget::new(64 << 10);
        let mut rest = budget.empty_charge();
        let keys: [&[u8]; 5] = [b"b", b"absent", b"c", b"a", b"b"];
        let mut seen: Vec<(usize, Option<Vec<u8>>)> = Vec::new();
        txn.multi_read_untracked_each(Partition::Node, &keys, Some(&budget), |slot, value| {
            rest.grow(budget.memory_limit() - budget.memory_used())?;
            seen.push((slot, value.map(<[u8]>::to_vec)));
            Ok::<(), StorageError>(())
        })
        .expect("nothing more is asked of the limit");
        let expected = [
            (0, Some(b"own".to_vec())),
            (1, None),
            (2, None),
            (3, Some(b"stored".to_vec())),
            (4, Some(b"own".to_vec())),
        ];
        assert_eq!(seen, expected, "read at {snapshot:?}");
    }
}

/// Two attempts that each satisfy an at-most-one bound alone cannot both
/// commit, and the second is refused before anything of it is applied.
///
/// This is the schedule snapshot isolation admits: the two write different
/// adjacency keys, so first-committer-wins sees no conflict, and each
/// validated the bound against a state where it held. Only the claim they
/// both state about the bound tells them apart.
#[test]
fn two_attempts_deciding_one_bound_cannot_both_commit() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{
        CardinalityMeasure, Claim, ClaimPredicate, ClaimScope, Direction,
    };

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let bound = || {
        Claim::new(
            ClaimScope::Incident {
                node: NodeId::from_raw(1),
                edge_type: "OWNS".to_string(),
                direction: Direction::Outgoing,
            },
            ClaimPredicate::CardinalityBound {
                measure: CardinalityMeasure::DistinctNeighbours,
                bound: coordinode_core::txn::invariant::CardinalityBound::AtMostOne,
                trend: coordinode_core::txn::invariant::CountTrend::Changes,
            },
            0,
        )
    };

    // Both attempts are open at once, which is what makes this a race rather
    // than a sequence.
    let mut first = mvcc_txn(&engine, &oracle);
    let mut second = mvcc_txn(&engine, &oracle);

    first.merge_adj_add(b"adj:OWNS:out:\x00\x00\x00\x00\x00\x00\x00\x01", 2);
    first.claim(bound());
    second.merge_adj_add(b"adj:OWNS:out:\x00\x00\x00\x00\x00\x00\x00\x01", 3);
    second.claim(bound());

    first
        .commit(&ctx)
        .expect("the first attempt decides the bound");

    let err = second
        .commit(&ctx)
        .expect_err("the second cannot decide the same bound");
    assert!(
        matches!(err, CommitError::InvariantRefused { .. }),
        "expected the invariant to refuse, got {err:?}"
    );
}

/// An attempt whose condition no longer holds is refused even with nobody
/// else in flight: the registry sees attempts, the evaluation sees the state
/// they have all committed, and neither is sufficient alone.
#[test]
fn a_condition_broken_by_committed_state_refuses_the_commit() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Adjacency, Claim, ClaimPredicate, ClaimScope};

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    // Somebody already made the pair adjacent.
    engine
        .merge(
            Partition::Adj,
            b"adj:TAGGED:out:\x00\x00\x00\x00\x00\x00\x00\x01",
            &crate::engine::merge::encode_add(2),
        )
        .expect("merge");

    // This attempt was built on having seen the pair absent.
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.claim(Claim::new(
        ClaimScope::Pair {
            source: NodeId::from_raw(1),
            target: NodeId::from_raw(2),
            edge_type: "TAGGED".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        0,
    ));
    txn.put(Partition::Node, b"node:claimed", b"v").unwrap();

    let err = txn.commit(&ctx).expect_err("the observation is stale");
    assert!(matches!(err, CommitError::InvariantRefused { .. }));
    assert_eq!(
        engine.get(Partition::Node, b"node:claimed").unwrap(),
        None,
        "a refused commit applied nothing"
    );
}

/// An attempt that states no condition is untouched by any of this: the
/// ordinary write path does not pay for a guard it does not need.
#[test]
fn an_attempt_with_no_claims_commits_as_before() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"node:plain", b"v").unwrap();
    txn.commit(&ctx).expect("commit");

    assert_eq!(
        engine
            .get(Partition::Node, b"node:plain")
            .unwrap()
            .as_deref(),
        Some(&b"v"[..])
    );
    assert_eq!(
        engine.claim_registry().reserved_claims(),
        0,
        "no claims were reserved for an attempt that stated none"
    );
}

/// Concurrent read-modify-write on one key loses nothing.
///
/// Each writer reads the value at its snapshot, writes the successor and
/// commits, retrying whenever it is told the key was taken. First-committer
/// -wins says every successful commit must have seen the value its predecessor
/// wrote, so the final value equals the number of successful commits. It does
/// not follow from validation alone: validation reads committed state, and
/// between one writer deciding the key is untouched and its write appearing,
/// another writer decides the same thing about the same key. Both used to be
/// applied, and the later one replaced the earlier without either being told.
#[test]
fn concurrent_writers_on_one_key_lose_no_update() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let (engine, oracle, _d) = test_engine();
    const WRITERS: usize = 8;
    const PER_WRITER: usize = 40;
    const KEY: &[u8] = b"node:contended";

    engine
        .put(Partition::Node, KEY, &0u64.to_le_bytes())
        .expect("seed");

    let commits = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..WRITERS {
            let engine = Arc::clone(&engine);
            let oracle = Arc::clone(&oracle);
            let commits = &commits;
            scope.spawn(move || {
                let wc = WriteConcern::default();
                for _ in 0..PER_WRITER {
                    // Retry until this writer's own increment lands. A refusal
                    // is the contract working, not a failure.
                    loop {
                        let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
                        let current = txn
                            .get(Partition::Node, KEY)
                            .expect("read")
                            .map(|v| {
                                u64::from_le_bytes(v.as_slice().try_into().expect("eight bytes"))
                            })
                            .unwrap_or(0);
                        txn.put(Partition::Node, KEY, &(current + 1).to_le_bytes())
                            .expect("stage");

                        let ctx = CommitContext {
                            write_concern: &wc,
                            pipeline: None,
                            id_gen: None,
                        };
                        match txn.commit(&ctx) {
                            Ok(_) => {
                                commits.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            Err(CommitError::Conflict(_)) => continue,
                            // A refusal of any other kind is a real failure,
                            // and naming it here says which one it was.
                            Err(e) => panic!("unexpected commit failure: {e:?}"),
                        }
                    }
                }
            });
        }
    });

    let stored = engine
        .get(Partition::Node, KEY)
        .expect("read")
        .expect("the key was seeded");
    let final_value = u64::from_le_bytes((&stored[..]).try_into().expect("eight bytes"));
    assert_eq!(
        final_value,
        commits.load(Ordering::Relaxed),
        "every successful commit must be represented in the value; a lower \
         value is an update that was applied and then silently replaced"
    );
    assert_eq!(
        final_value,
        (WRITERS * PER_WRITER) as u64,
        "and every writer's work must eventually land"
    );
    assert_eq!(
        engine.pending_commits().in_flight(),
        0,
        "no commit holds an admission after it is done"
    );
}

/// A reader never sees part of a batch.
///
/// The whole batch lands at one sequence number, but not at one instant: the
/// apply walks it key by key. A reader whose snapshot covers that number
/// while the walk is still going would answer from a prefix of a transaction
/// that has not finished, which is neither the state before it nor the state
/// after. The registration is what stops the snapshot short of it.
#[test]
fn a_reader_never_sees_part_of_a_batch() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const KEYS: usize = 1_000;
    let (engine, oracle, _d) = test_engine();
    let key = |i: usize| format!("node:batch:{i:04}").into_bytes();

    let done = AtomicBool::new(false);
    let observations = std::thread::scope(|scope| {
        let reader = {
            let engine = Arc::clone(&engine);
            let done = &done;
            scope.spawn(move || {
                let mut seen_counts = Vec::new();
                let mut saw_complete = false;
                while !done.load(Ordering::Relaxed) || !saw_complete {
                    let snap = engine.snapshot();
                    let present = (0..KEYS)
                        .filter(|i| {
                            engine
                                .snapshot_get(&snap, Partition::Node, &key(*i))
                                .expect("read")
                                .is_some()
                        })
                        .count();
                    if present == KEYS {
                        saw_complete = true;
                    }
                    seen_counts.push(present);
                }
                seen_counts
            })
        };

        let mut txn = mvcc_txn(&engine, &oracle);
        for i in 0..KEYS {
            txn.put(Partition::Node, &key(i), b"v").expect("stage");
        }
        let wc = WriteConcern::default();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        txn.commit(&ctx).expect("commit");
        done.store(true, Ordering::Relaxed);

        reader.join().expect("reader")
    });

    let partial: Vec<usize> = observations
        .iter()
        .copied()
        .filter(|n| *n != 0 && *n != KEYS)
        .collect();
    assert!(
        partial.is_empty(),
        "a reader saw a partial batch: {} of {} observations were neither \
         empty nor complete, first few {:?}",
        partial.len(),
        observations.len(),
        &partial[..partial.len().min(5)]
    );
    assert!(
        observations.contains(&KEYS),
        "the reader never saw the batch at all, so it proved nothing"
    );
}

/// Commutative operands are exempt from the fence, as they are from
/// validation.
///
/// Two commits that merge into one adjacency list are not competing for it:
/// the merge operator is what orders them, and excluding one would serialise
/// the super-node writes that path exists to keep parallel. The guarantee
/// this test holds is that the exemption is real and not an accident of
/// timing: both commit, and both operands are in the result.
#[test]
fn commits_that_only_merge_do_not_exclude_each_other() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let key = b"adj:KNOWS:out:\x00\x00\x00\x00\x00\x00\x00\x01";

    let mut first = mvcc_txn(&engine, &oracle);
    let mut second = mvcc_txn(&engine, &oracle);
    first.merge_adj_add(key, 2);
    second.merge_adj_add(key, 3);

    for txn in [&mut first, &mut second] {
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        txn.commit(&ctx)
            .expect("a merge operand competes with nobody");
    }

    let stored = engine
        .get(Partition::Adj, key)
        .expect("get")
        .expect("posting");
    assert_eq!(
        PostingList::from_bytes(&stored).expect("decode").as_slice(),
        &[2, 3],
        "both operands are in the result: neither commit excluded the other"
    );
    assert_eq!(engine.pending_commits().in_flight(), 0);
}

/// A node document delta is a write of its record, so first-committer-wins
/// holds over it as over a whole write: two attempts from one view that both
/// change one node do not both commit, whichever form each write takes.
/// Otherwise `SET n.x = n.x + 1` from two clients, each written as a delta,
/// would both land on the value both read and lose an update.
#[test]
fn node_deltas_on_one_record_conflict_like_whole_writes() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::types::Value;

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let key = b"node:\x00\x00:\x00\x00\x00\x00\x00\x00\x00\x01";
    let set = |v: i64| {
        DocDelta::SetProperty {
            target: PathTarget::PropField(1),
            key: None,
            value: Value::Int(v),
        }
        .encode()
        .expect("encode")
    };
    let mut base = NodeRecord::new(coordinode_core::schema::label_id::FIRST_LABEL_ID);
    base.set(1, Value::Int(0));
    let mut create = mvcc_txn(&engine, &oracle);
    create
        .put(Partition::Node, key, &base.to_msgpack().expect("encode"))
        .expect("stage");
    create.commit(&ctx()).expect("create");

    for second_whole in [false, true] {
        let mut first = mvcc_txn(&engine, &oracle);
        let mut second = mvcc_txn(&engine, &oracle);
        first.push_node_delta(key.to_vec(), set(1)).expect("stage");
        if second_whole {
            second
                .put(Partition::Node, key, &base.to_msgpack().expect("encode"))
                .expect("stage");
        } else {
            second.push_node_delta(key.to_vec(), set(2)).expect("stage");
        }
        first.commit(&ctx()).expect("the first committer wins");
        match second.commit(&ctx()) {
            Err(CommitError::Conflict(_)) => {}
            other => panic!(
                "a second write of the record from the same view must conflict \
                 (whole write: {second_whole}), got {other:?}"
            ),
        }
        let stored = engine
            .get(Partition::Node, key)
            .expect("get")
            .expect("node");
        let record = NodeRecord::from_msgpack(&stored).expect("decode");
        assert_eq!(record.props.get(&1), Some(&Value::Int(1)));
    }
    assert_eq!(engine.pending_commits().in_flight(), 0);
}

/// A node written whole and then changed by a delta in one attempt (created,
/// then SET, in one statement) commits as one record with the change in it:
/// the engine refuses a batch carrying a put and a merge for one key, and an
/// apply that fails stops the node's consensus. A delta of a node the attempt
/// then deletes goes with the node.
#[test]
fn deltas_of_a_node_written_whole_in_the_same_attempt_fold_into_it() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::types::Value;

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let created = b"node:\x00\x00:\x00\x00\x00\x00\x00\x00\x00\x07";
    let deleted = b"node:\x00\x00:\x00\x00\x00\x00\x00\x00\x00\x08";
    let set = |v: i64| {
        DocDelta::SetProperty {
            target: PathTarget::PropField(2),
            key: None,
            value: Value::Int(v),
        }
        .encode()
        .expect("encode")
    };
    let mut record = NodeRecord::new(coordinode_core::schema::label_id::FIRST_LABEL_ID);
    record.set(1, Value::String("a".into()));
    let bytes = record.to_msgpack().expect("encode");

    let mut seed = mvcc_txn(&engine, &oracle);
    seed.put(Partition::Node, deleted, &bytes).expect("stage");
    seed.commit(&ctx()).expect("seed");

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, created, &bytes).expect("stage");
    txn.push_node_delta(created.to_vec(), set(5))
        .expect("stage");
    txn.push_node_delta(deleted.to_vec(), set(6))
        .expect("stage");
    txn.delete(Partition::Node, deleted).expect("stage");
    txn.commit(&ctx())
        .expect("one record per key reaches the engine");

    let stored = engine
        .get(Partition::Node, created)
        .expect("get")
        .expect("created");
    let stored = NodeRecord::from_msgpack(&stored).expect("decode");
    assert_eq!(stored.props.get(&1), Some(&Value::String("a".into())));
    assert_eq!(stored.props.get(&2), Some(&Value::Int(5)));
    assert_eq!(engine.get(Partition::Node, deleted).expect("get"), None);
}

/// A read between two commits waits for the one below it and not for the one
/// above.
///
/// The arrangement the contract names: work pending at 100, other work
/// applied at 200, a read at 150. The read covers the pending commit, so it
/// cannot be answered until that commit lands; it does not cover the one at
/// 200, which is therefore none of its business. Answering by comparing
/// against the highest applied timestamp would get this backwards, which is
/// why the two are not the same number.
#[test]
fn a_read_waits_for_pending_work_below_it_and_not_above_it() {
    use crate::engine::pending::PendingCommits;
    use std::time::Duration;

    let pending = PendingCommits::new(16);

    let node = crate::engine::scope::store_tree(Partition::Node);
    let _at_100 = pending
        .admit_allocated(|| 100, vec![(node, b"a".to_vec())], Vec::new(), None)
        .expect("admit")
        .1;
    let _at_200 = pending
        .admit_allocated(|| 200, vec![(node, b"b".to_vec())], Vec::new(), None)
        .expect("admit")
        .1;

    // A read at 150 is held by the commit at 100.
    let blocking = pending
        .await_complete_at(150, Duration::from_millis(20))
        .expect_err("the commit at 100 is inside this read");
    assert_eq!(blocking, 100);

    // And the snapshot it would otherwise be given stops at 100, not at 200:
    // the highest applied number says nothing about the hole below it.
    assert_eq!(pending.snapshot_floor(|| 250), 100);
}

/// A commit in flight confined to namespace A neither holds namespace B's
/// view below B's own published versions nor makes a write in B conflict
/// with them: with A pending below it, a B transaction reads the version B
/// published, updates it and commits. A replacement of the same B record
/// after that read still conflicts. Bug prevented: a slow commit in one
/// namespace aged every other namespace's reads and refused their updates
/// of records nobody else had touched.
#[test]
fn a_commit_in_flight_in_one_namespace_neither_ages_nor_refuses_another() {
    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        crate::engine::core::Deployment::open_embedded(&config, Arc::clone(&oracle)).unwrap();
    let a = deployment
        .engine(deployment.create_namespace("a").unwrap())
        .unwrap();
    let b = deployment
        .engine(deployment.create_namespace("b").unwrap())
        .unwrap();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    const KEY: &[u8] = b"record-of-b";
    let value = |txn: &mut Transaction<'_>| txn.get(Partition::Node, KEY).unwrap();
    // A transaction of b at the view a read of b takes.
    let view_txn = || {
        let view = b.view_snapshot();
        Transaction::new(&b, Some(&oracle), Timestamp::from_raw(view), Some(view))
    };

    let (_, held) = a
        .pending_commits()
        .admit(
            || oracle.next().as_raw(),
            vec![(a.tree_id(Partition::Node), b"record-of-a".to_vec())],
            Vec::new(),
            (
                crate::engine::pending::EffectOwner::Namespace(a.namespace()),
                crate::engine::pending::Footprint::Unknown,
            ),
            crate::engine::pending::AdmissionWait::Refuse,
            None,
        )
        .expect("a commit confined to namespace a in flight");

    let mut first = view_txn();
    first.put(Partition::Node, KEY, b"published").unwrap();
    first
        .commit(&ctx)
        .expect("b publishes a version above a's pending one");

    let mut update = view_txn();
    assert_eq!(
        value(&mut update).as_deref(),
        Some(&b"published"[..]),
        "b's view holds b's version above a's pending commit"
    );
    update.put(Partition::Node, KEY, b"updated").unwrap();
    update
        .commit(&ctx)
        .expect("a's pending commit does not refuse b's update");

    let mut stale = view_txn();
    assert_eq!(value(&mut stale).as_deref(), Some(&b"updated"[..]));
    let mut racer = view_txn();
    racer.put(Partition::Node, KEY, b"replaced").unwrap();
    racer.commit(&ctx).expect("a replacement after the read");
    stale.put(Partition::Node, KEY, b"lost").unwrap();
    let refused = stale
        .commit(&ctx)
        .expect_err("a replacement after the read still conflicts");
    assert!(matches!(refused, CommitError::Conflict(_)), "{refused:?}");

    drop(held);
    assert_eq!(
        b.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"replaced"[..])
    );
}

/// An attempt writing only its namespace's rows is registered as confined
/// to that namespace; one that also writes state the deployment holds for
/// every namespace is registered as shared, so every namespace's view waits
/// for it. Bug prevented: a deployment record changed by one namespace's
/// commit left out of another namespace's view while it was in flight.
#[test]
fn an_attempt_is_confined_to_its_namespace_unless_it_writes_shared_state() {
    use crate::engine::pending::EffectOwner;
    let (engine, oracle, _d) = test_engine();
    let mut rows = mvcc_txn(&engine, &oracle);
    rows.put(Partition::Node, b"row", b"v").unwrap();
    assert_eq!(
        rows.effect_owner(),
        EffectOwner::Namespace(engine.namespace())
    );
    let mut shared = mvcc_txn(&engine, &oracle);
    shared.put(Partition::Node, b"row", b"v").unwrap();
    shared
        .put(Partition::Deployment, b"deployment-record", b"v")
        .unwrap();
    assert_eq!(shared.effect_owner(), EffectOwner::Shared);

    // A field binding is decided in the namespace's own Schema tree.
    let mut fields = mvcc_txn(&engine, &oracle);
    fields.put(Partition::Node, b"row", b"v").unwrap();
    fields.stage_catalog_change(MetadataCommand::RegisterFields {
        names: vec!["name".into()],
    });
    assert_eq!(
        fields.effect_owner(),
        EffectOwner::Namespace(engine.namespace()),
        "a binding of this namespace's fields stays its own"
    );
    // A namespace of the deployment's catalog is everyone's.
    let mut catalog = mvcc_txn(&engine, &oracle);
    catalog.stage_catalog_change(MetadataCommand::CreateNamespace {
        name: "other".into(),
        token: [7; coordinode_core::namespace::NAMESPACE_TOKEN_LEN],
        storage: Default::default(),
    });
    assert_eq!(catalog.effect_owner(), EffectOwner::Shared);
}

/// Two namespaces of one deployment keep keys of the same bytes in trees of
/// their own, so a commit in flight on a key of one does not refuse a commit
/// on the same key of the other, while a second commit on it in the same
/// namespace is still refused. Bug prevented: stores of several namespaces
/// publishing one schema together refused by each other's index definitions,
/// whose keys are the same bytes in every namespace.
#[test]
fn a_key_in_flight_in_one_namespace_leaves_the_same_key_of_another_free() {
    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        crate::engine::core::Deployment::open_embedded(&config, Arc::clone(&oracle)).unwrap();
    let a = deployment
        .engine(deployment.create_namespace("a").unwrap())
        .unwrap();
    let b = deployment
        .engine(deployment.create_namespace("b").unwrap())
        .unwrap();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    const KEY: &[u8] = b"definition-of-one-name";

    let (_, held) = a
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(a.tree_id(Partition::Node), KEY.to_vec())],
            Vec::new(),
            None,
        )
        .expect("a commit of namespace a in flight on the key");

    let mut in_b = mvcc_txn(&b, &oracle);
    in_b.put(Partition::Node, KEY, b"of-b").unwrap();
    in_b.commit(&ctx)
        .expect("namespace a's commit in flight does not hold namespace b's key");

    let mut in_a = mvcc_txn(&a, &oracle);
    in_a.put(Partition::Node, KEY, b"of-a").unwrap();
    let err = in_a
        .commit(&ctx)
        .expect_err("namespace a's own commit in flight still holds its key");
    assert!(matches!(err, CommitError::Conflict(_)), "{err:?}");

    drop(held);
    assert_eq!(
        a.get(Partition::Node, KEY).unwrap(),
        None,
        "nothing of a applied"
    );
    assert_eq!(
        b.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"of-b"[..])
    );
}

/// A write conditioned on the record's version lands while the version is
/// what the caller read, and is refused once somebody else has moved it.
#[test]
fn a_conditional_write_lands_only_at_the_version_it_named() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    const KEY: &[u8] = b"node:claimed";

    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    // Create-if-absent: the condition with nothing on the other side.
    let mut create = mvcc_txn(&engine, &oracle);
    create.put(Partition::Node, KEY, b"first").expect("stage");
    create
        .expect_version(Partition::Node, KEY, None)
        .expect("the record must not exist");
    create.commit(&ctx()).expect("nothing was there");

    let version = engine
        .record_version(Partition::Node, KEY)
        .expect("version")
        .expect("the record is there now");

    // The same condition a second time: the record exists, so it fails, and
    // the error carries what is there rather than making the caller look.
    let mut again = mvcc_txn(&engine, &oracle);
    again.put(Partition::Node, KEY, b"second").expect("stage");
    again
        .expect_version(Partition::Node, KEY, None)
        .expect("state the condition");
    match again.commit(&ctx()) {
        Err(CommitError::RevisionMismatch { expected, current }) => {
            assert_eq!(expected, None);
            assert_eq!(current, Some(version));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"first"[..]),
        "a refused conditional write applied nothing"
    );

    // Against the version that is actually there, it lands.
    let mut update = mvcc_txn(&engine, &oracle);
    update.put(Partition::Node, KEY, b"second").expect("stage");
    update
        .expect_version(Partition::Node, KEY, Some(version))
        .expect("state the condition");
    update.commit(&ctx()).expect("the version still matches");
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"second"[..])
    );

    // And the version it named is now stale: the write moved it.
    let mut stale = mvcc_txn(&engine, &oracle);
    stale.put(Partition::Node, KEY, b"third").expect("stage");
    stale
        .expect_version(Partition::Node, KEY, Some(version))
        .expect("state the condition");
    match stale.commit(&ctx()) {
        Err(CommitError::RevisionMismatch { expected, current }) => {
            assert_eq!(expected, Some(version));
            assert_ne!(current, Some(version), "the record moved");
            assert!(current.is_some(), "and it is still there");
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }
}

/// A copy of a partition installed on another member keeps every record's
/// revision, though the install writes all its rows at one physical sequence
/// number: two records written by different commits read back their own
/// commits there. A later commit applied on top moves only the record it
/// writes, and a version read before it is refused afterwards.
#[test]
fn an_installed_copy_keeps_each_records_revision() {
    const KEY: &[u8] = b"node:00:00000001";
    const OTHER: &[u8] = b"node:00:00000002";
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let (source, source_oracle, _s) = test_engine();
    let write = |key: &[u8], value: &[u8]| {
        let mut txn = mvcc_txn(&source, &source_oracle);
        txn.put(Partition::Node, key, value).expect("stage");
        txn.commit(&ctx()).expect("commit");
        source
            .record_version(Partition::Node, key)
            .expect("version")
            .expect("written")
    };
    let c1 = write(KEY, b"first");
    let c2 = write(OTHER, b"other");
    assert_ne!(c1, c2);

    let (engine, oracle, _d) = test_engine();
    engine
        .install_raft_image(
            &[Partition::Node],
            crate::engine::core::RowsCopy::of_store(&source),
            1,
            b"payload",
            &[],
            None,
        )
        .expect("install the copy");
    let version = |key: &[u8]| {
        engine
            .record_version(Partition::Node, key)
            .expect("version")
            .expect("installed")
    };
    assert_eq!(version(KEY), c1, "the copy keeps the first record's commit");
    assert_eq!(version(OTHER), c2, "and the second's");
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"first"[..])
    );

    // The tail: an ordinary commit on the copy replaces one record.
    let mut tail = mvcc_txn(&engine, &oracle);
    tail.put(Partition::Node, KEY, b"second").expect("stage");
    tail.expect_version(Partition::Node, KEY, Some(c1))
        .expect("state the condition");
    tail.commit(&ctx())
        .expect("the installed revision is the current one");
    let c3 = version(KEY);
    assert!(c3 > c1, "the replacement carries its own commit");
    assert_eq!(
        version(OTHER),
        c2,
        "the record it did not write keeps its own"
    );

    let mut stale = mvcc_txn(&engine, &oracle);
    stale.put(Partition::Node, KEY, b"third").expect("stage");
    stale
        .expect_version(Partition::Node, KEY, Some(c1))
        .expect("state the condition");
    match stale.commit(&ctx()) {
        Err(CommitError::RevisionMismatch { expected, current }) => {
            assert_eq!(expected, Some(c1));
            assert_eq!(current, Some(c3));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"second"[..]),
        "the refused commit applied nothing"
    );
}

/// A record of unknown commit written again as it stands, conditioned on its
/// commit still being unknown, gets one version: the write's. A second such
/// write (a pass whose reply was lost, run again) is refused and leaves that
/// version; so is one staged before another write gave the record a version
/// of its own, which keeps that write. A condition naming a real version of
/// a record of unknown commit is refused as unanswerable.
#[test]
fn a_record_of_unknown_commit_is_given_one_version() {
    use crate::engine::UNKNOWN_REVISION;
    const KEY: &[u8] = b"node:00:00000001";
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut create = mvcc_txn(&engine, &oracle);
    create
        .put(Partition::Node, KEY, b"as it stands")
        .expect("stage");
    create.commit(&ctx()).expect("create");
    assert!(
        engine
            .forget_revision(Partition::Node, KEY)
            .expect("forget")
    );
    assert!(matches!(
        engine.record_version(Partition::Node, KEY),
        Err(StorageError::RevisionUnavailable { .. })
    ));

    let rewrite = || {
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.expect_condition(Partition::Node, KEY, Some(UNKNOWN_REVISION))
            .expect("state the condition");
        txn.put(Partition::Node, KEY, b"as it stands")
            .expect("stage");
        txn
    };
    let mut lost_reply = rewrite();
    rewrite().commit(&ctx()).expect("still unknown");
    let given = engine
        .record_version(Partition::Node, KEY)
        .expect("version")
        .expect("there");
    assert!(
        matches!(
            lost_reply.commit(&ctx()),
            Err(CommitError::RevisionMismatch { expected: Some(UNKNOWN_REVISION), current })
                if current == Some(given)
        ),
        "a second pass gives no second version"
    );
    assert_eq!(
        engine
            .record_version(Partition::Node, KEY)
            .expect("version"),
        Some(given)
    );

    // Unknown again; a change lands between the pass's read and its commit.
    assert!(
        engine
            .forget_revision(Partition::Node, KEY)
            .expect("forget")
    );
    let mut pass = rewrite();
    let mut change = mvcc_txn(&engine, &oracle);
    change.put(Partition::Node, KEY, b"changed").expect("stage");
    change.commit(&ctx()).expect("the change");
    let changed = engine
        .record_version(Partition::Node, KEY)
        .expect("version")
        .expect("there");
    assert!(matches!(
        pass.commit(&ctx()),
        Err(CommitError::RevisionMismatch { current, .. }) if current == Some(changed)
    ));
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"changed"[..]),
        "the change is not written over"
    );
    assert_eq!(
        engine
            .record_version(Partition::Node, KEY)
            .expect("version"),
        Some(changed)
    );

    assert!(
        engine
            .forget_revision(Partition::Node, KEY)
            .expect("forget")
    );
    let mut named = mvcc_txn(&engine, &oracle);
    named
        .expect_version(Partition::Node, KEY, Some(changed))
        .expect("state the condition");
    named.put(Partition::Node, KEY, b"named").expect("stage");
    assert!(matches!(
        named.commit(&ctx()),
        Err(CommitError::Storage(
            StorageError::RevisionUnavailable { .. }
        ))
    ));
}

/// A caller's version condition on a record of unknown commit is refused
/// whatever it names, zero and absence included, and nothing is written:
/// the state the engine's own rewrite is conditioned on is not a version a
/// caller can hold, so naming zero cannot write past a lost revision. Every
/// public form taking a caller's number holds to it: a plain condition, a
/// write built on as written at a version, and an index definition binding.
#[test]
fn a_callers_condition_on_a_record_of_unknown_commit_is_refused() {
    const KEY: &[u8] = b"node:00:00000001";
    const DEFINITION: &[u8] = b"idx:def:by_name";
    const SIDE: &[u8] = b"node:00:00000002";
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut create = mvcc_txn(&engine, &oracle);
    create
        .put(Partition::Node, KEY, b"as it stands")
        .expect("stage");
    create
        .put(Partition::Schema, DEFINITION, b"as it stands")
        .expect("stage");
    create.commit(&ctx()).expect("create");
    assert!(
        engine
            .forget_revision(Partition::Node, KEY)
            .expect("forget")
    );
    assert!(
        engine
            .forget_revision(Partition::Schema, DEFINITION)
            .expect("forget")
    );

    type State = fn(&mut Transaction) -> StorageResult<()>;
    let forms: [(&str, State); 5] = [
        ("expect_version Some(0)", |txn| {
            txn.expect_version(Partition::Node, KEY, Some(0))
        }),
        ("expect_version None", |txn| {
            txn.expect_version(Partition::Node, KEY, None)
        }),
        ("accept_written_at 0", |txn| {
            txn.accept_written_at(Partition::Node, KEY, 0)
        }),
        ("bind_index_definition Some(0)", |txn| {
            txn.bind_index_definition(DEFINITION, Some(0))
        }),
        ("bind_index_definition None", |txn| {
            txn.bind_index_definition(DEFINITION, None)
        }),
    ];
    for (form, state) in forms {
        let mut txn = mvcc_txn(&engine, &oracle);
        state(&mut txn).expect("state the condition");
        txn.put(Partition::Node, SIDE, b"side effect")
            .expect("stage");
        assert!(
            matches!(
                txn.commit(&ctx()),
                Err(CommitError::Storage(
                    StorageError::RevisionUnavailable { .. }
                ))
            ),
            "{form} is refused"
        );
    }
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"as it stands"[..])
    );
    assert_eq!(
        engine.get(Partition::Node, SIDE).unwrap(),
        None,
        "no side effect"
    );
    assert!(matches!(
        engine.record_version(Partition::Node, KEY),
        Err(StorageError::RevisionUnavailable { .. })
    ));
    assert!(matches!(
        engine.record_version(Partition::Schema, DEFINITION),
        Err(StorageError::RevisionUnavailable { .. })
    ));
}

/// A caller's binding of an index definition holds after the engine's own
/// path bound the same definition in the transaction: the engine's
/// condition on a definition of unknown commit admits the write, the
/// caller's refuses it, and the caller's is the one asked for. Bound the
/// other way round, or by the engine alone, the outcome is as before.
#[test]
fn a_callers_binding_holds_after_the_engine_bound_the_definition() {
    use crate::engine::UNKNOWN_REVISION;
    const DEFINITION: &[u8] = b"idx:def:by_name";
    const SIDE: &[u8] = b"node:00:00000002";
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut create = mvcc_txn(&engine, &oracle);
    create
        .put(Partition::Schema, DEFINITION, b"as it stands")
        .expect("stage");
    create.commit(&ctx()).expect("create");
    assert!(
        engine
            .forget_revision(Partition::Schema, DEFINITION)
            .expect("forget")
    );

    let bound = |engine_first: Option<bool>| {
        let mut txn = mvcc_txn(&engine, &oracle);
        match engine_first {
            Some(true) => {
                txn.bind_index_condition(DEFINITION, Some(UNKNOWN_REVISION))
                    .expect("engine binds");
                txn.bind_index_definition(DEFINITION, Some(0))
                    .expect("caller binds");
            }
            Some(false) => {
                txn.bind_index_definition(DEFINITION, Some(0))
                    .expect("caller binds");
                txn.bind_index_condition(DEFINITION, Some(UNKNOWN_REVISION))
                    .expect("engine binds");
            }
            None => {
                txn.bind_index_condition(DEFINITION, Some(UNKNOWN_REVISION))
                    .expect("engine binds");
                txn.bind_index_condition(DEFINITION, Some(UNKNOWN_REVISION))
                    .expect("engine binds again");
            }
        }
        txn.put(Partition::Node, SIDE, b"side effect")
            .expect("stage");
        txn
    };
    for engine_first in [true, false] {
        assert!(
            matches!(
                bound(Some(engine_first)).commit(&ctx()),
                Err(CommitError::Storage(
                    StorageError::RevisionUnavailable { .. }
                ))
            ),
            "the caller's binding refuses (engine first: {engine_first})"
        );
        assert_eq!(
            engine.get(Partition::Node, SIDE).unwrap(),
            None,
            "no side effect"
        );
    }
    bound(None)
        .commit(&ctx())
        .expect("the engine's own binding admits the write");
    assert_eq!(
        engine.get(Partition::Node, SIDE).unwrap().as_deref(),
        Some(&b"side effect"[..])
    );
}

/// Two claimers race for one record and exactly one wins. The loser is told
/// which version is there, which is what makes its next attempt a decision
/// rather than another guess.
#[test]
fn two_claimers_of_one_record_produce_one_winner() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    const KEY: &[u8] = b"node:lease";

    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut first = mvcc_txn(&engine, &oracle);
    let mut second = mvcc_txn(&engine, &oracle);
    for (txn, holder) in [(&mut first, &b"first"[..]), (&mut second, &b"second"[..])] {
        txn.put(Partition::Node, KEY, holder).expect("stage");
        txn.expect_version(Partition::Node, KEY, None)
            .expect("each believes the lease is free");
    }

    first.commit(&ctx()).expect("the first claimer takes it");
    let refusal = second
        .commit(&ctx())
        .expect_err("the lease is no longer free");
    let CommitError::RevisionMismatch { current, .. } = refusal else {
        panic!("expected a version mismatch, got {refusal:?}");
    };
    assert_eq!(
        current,
        engine
            .record_version(Partition::Node, KEY)
            .expect("version"),
        "the refusal carries the version that is actually there"
    );
    assert_eq!(
        engine.get(Partition::Node, KEY).unwrap().as_deref(),
        Some(&b"first"[..]),
        "the loser overwrote nothing"
    );
}

/// A condition stated by a transaction that writes nothing is still decided.
/// A caller uses such a commit to confirm a record has not moved; answering
/// it with success without looking tells it the record is where it named.
#[test]
fn a_condition_without_a_write_is_still_checked() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    const KEY: &[u8] = b"node:checked";

    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut create = mvcc_txn(&engine, &oracle);
    create.put(Partition::Node, KEY, b"there").expect("stage");
    create.commit(&ctx()).expect("create");
    let version = engine
        .record_version(Partition::Node, KEY)
        .expect("version")
        .expect("the record is there");

    let mut absent = mvcc_txn(&engine, &oracle);
    absent
        .expect_version(Partition::Node, KEY, None)
        .expect("state the condition");
    match absent.commit(&ctx()) {
        Err(CommitError::RevisionMismatch { expected, current }) => {
            assert_eq!(expected, None);
            assert_eq!(current, Some(version));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }

    let mut matching = mvcc_txn(&engine, &oracle);
    matching
        .expect_version(Partition::Node, KEY, Some(version))
        .expect("state the condition");
    matching
        .commit(&ctx())
        .expect("the record is at that version");
}

/// A commit whose writes depend on a record it read is refused when another
/// transaction wrote or deleted that record since, for a node and for a
/// relationship's stored instance alike. A record of a partition no read
/// protection covers, and one left as it was, refuse nothing.
#[test]
fn a_commit_depending_on_a_record_changed_since_its_view_is_refused() {
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    const READ: &[u8] = b"node:read";
    const WRITTEN: &[u8] = b"node:written";

    /// What another transaction did to the record since it was read.
    #[derive(Debug)]
    enum Change {
        Written,
        Deleted,
    }

    // (partition, the other transaction's change of the record, refused)
    let cases = [
        (Partition::Node, Some(Change::Written), true),
        (Partition::Node, None, false),
        (Partition::EdgeProp, Some(Change::Written), true),
        (Partition::EdgeProp, Some(Change::Deleted), true),
        (Partition::EdgeProp, None, false),
        (Partition::Idx, Some(Change::Written), false),
    ];
    for (part, change, refused) in cases {
        let case = format!("{part:?} {change:?}");
        let (engine, oracle, _d) = test_engine();
        let mut seed = mvcc_txn(&engine, &oracle);
        seed.put(part, READ, b"as read").expect("stage");
        seed.commit(&ctx()).expect("seed");

        let mut depends = mvcc_txn(&engine, &oracle);
        depends.protect_read(part, READ);
        depends.put(Partition::Node, WRITTEN, b"w").expect("stage");

        if let Some(change) = change {
            let mut other = mvcc_txn(&engine, &oracle);
            match change {
                Change::Written => other.put(part, READ, b"changed").expect("stage"),
                Change::Deleted => other.delete(part, READ).expect("stage"),
            }
            other.commit(&ctx()).expect("the other commits");
        }

        let outcome = depends.commit(&ctx());
        let written = engine.get(Partition::Node, WRITTEN).unwrap();
        if refused {
            let Err(CommitError::Conflict(message)) = outcome else {
                panic!("{case}: expected a conflict, got {outcome:?}");
            };
            assert!(
                message.contains(&format!("the {part:?} partition")),
                "{case}: {message}"
            );
            assert_eq!(written, None, "{case}: nothing of it is written");
        } else {
            outcome.expect(&case);
            assert_eq!(written.as_deref(), Some(&b"w"[..]), "{case}");
        }
    }
}

/// A record a transaction conditions on but does not write is protected
/// from a commit in flight that writes it. Without that, the condition is
/// checked against committed state, the other commit lands after, and this
/// transaction's writes stand on a version that no longer exists.
#[test]
fn a_condition_on_a_record_being_written_by_another_commit_is_refused() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    const GUARD: &[u8] = b"node:guard";
    const WRITTEN: &[u8] = b"node:written";

    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut create = mvcc_txn(&engine, &oracle);
    create.put(Partition::Node, GUARD, b"v1").expect("stage");
    create.commit(&ctx()).expect("create");
    let version = engine
        .record_version(Partition::Node, GUARD)
        .expect("version")
        .expect("the guard is there");

    // Another commit has validated and is about to write the guard.
    let in_flight = engine
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(engine.tree_id(Partition::Node), GUARD.to_vec())],
            Vec::new(),
            None,
        )
        .expect("admit the other commit");

    let mut guarded = mvcc_txn(&engine, &oracle);
    guarded
        .expect_version(Partition::Node, GUARD, Some(version))
        .expect("state the condition");
    guarded.put(Partition::Node, WRITTEN, b"x").expect("stage");
    match guarded.commit(&ctx()) {
        Err(CommitError::Conflict(_)) => {}
        other => panic!("expected a conflict with the commit in flight, got {other:?}"),
    }
    assert_eq!(
        engine.get(Partition::Node, WRITTEN).unwrap(),
        None,
        "a refused commit applied nothing"
    );
    drop(in_flight);
}

/// A merge-composed record has no version, and asking for one is refused
/// rather than answered. Folding operands has no single commit that wrote the
/// row, so a conditional write over it would be a condition on nothing.
#[test]
fn a_merge_composed_record_has_no_version_to_condition_on() {
    let (engine, oracle, _d) = test_engine();

    for part in [Partition::Adj, Partition::Counter] {
        let err = engine
            .record_version(part, b"whatever")
            .expect_err("a folded row has no single writer");
        assert!(
            format!("{err}").contains("merge-composed"),
            "the refusal should say why, got {err}"
        );

        let mut txn = mvcc_txn(&engine, &oracle);
        let err = txn
            .expect_version(part, b"whatever", None)
            .expect_err("and cannot be conditioned on");
        assert!(format!("{err}").contains("merge-composed"));
    }
}

/// Folding the mutations does not fold what they protect.
///
/// The commit coalesces a run of adjacency adds on one key into a single
/// batch operand, which is the point of the merge path. The conditions those
/// adds stated are held apart from the operands and survive that reduction:
/// the attempt still carries one claim per endpoint it referenced, and the
/// commit still decides each of them.
#[test]
fn composing_the_deltas_preserves_the_claims_they_carried() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    let hub = b"adj:OWNS:out:\x00\x00\x00\x00\x00\x00\x00\x01";
    for peer in 2..8_u64 {
        txn.merge_adj_add(hub, peer);
        txn.claim(Claim::new(
            ClaimScope::Node(NodeId::from_raw(peer)),
            ClaimPredicate::EndpointAlive,
            txn.schema_generation(),
        ));
    }

    assert_eq!(
        txn.claims().len(),
        6,
        "one claim per endpoint referenced, whatever the operands fold into"
    );

    txn.commit(&ctx).expect("commit");

    // The six adds became one batch operand; the six conditions did not
    // become one condition, and each was decided.
    let stored = engine
        .get(Partition::Adj, hub)
        .expect("get")
        .expect("posting");
    let plist = PostingList::from_bytes(&stored).expect("decode");
    assert_eq!(plist.as_slice(), &[2, 3, 4, 5, 6, 7]);
}

/// Two attempts that began at one read timestamp are still two attempts.
///
/// Transactions opened with no commit between them share their read
/// timestamp, which is the ordinary case. If the reservation were keyed by
/// that timestamp, the second would replace the first's claims instead of
/// being checked against them, and releasing either would drop both.
#[test]
fn attempts_sharing_a_read_timestamp_do_not_share_a_reservation() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, ClaimSet};

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    let generation = txn.schema_generation();
    txn.merge_adj_add(b"adj:R:out:\x00\x00\x00\x00\x00\x00\x00\x02", 1);
    txn.claim(Claim::new(
        ClaimScope::Node(NodeId::from_raw(1)),
        ClaimPredicate::EndpointAlive,
        generation,
    ));

    // Another attempt that began at the same read timestamp is in flight,
    // deleting the node this one attaches to.
    let mut destroying = ClaimSet::new();
    destroying.insert(Claim::new(
        ClaimScope::Node(NodeId::from_raw(1)),
        ClaimPredicate::EndpointDestroyed,
        generation,
    ));
    let _in_flight = engine
        .claim_registry()
        .reserve_held(txn.read_ts().as_raw(), &destroying)
        .expect("the other attempt holds its reservation");

    assert!(
        matches!(txn.commit(&ctx), Err(CommitError::InvariantRefused { .. })),
        "an attachment committed beside a deletion of its endpoint"
    );
}

/// A refusal is clean, which is what makes the retry it advises safe: nothing
/// of the attempt is applied and the guard budget it held is returned. A
/// refusal that left either behind would turn a retry into a second attempt
/// racing the remains of the first.
#[test]
fn a_refused_attempt_leaves_neither_writes_nor_reservations() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Adjacency, Claim, ClaimPredicate, ClaimScope};

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"node:refused", b"v").unwrap();
    txn.merge_adj_add(b"adj:TAGGED:out:\x00\x00\x00\x00\x00\x00\x00\x01", 2);
    txn.claim(Claim::new(
        ClaimScope::Pair {
            source: NodeId::from_raw(1),
            target: NodeId::from_raw(2),
            edge_type: "TAGGED".to_string(),
        },
        // An observation that was already untrue when it was made: the
        // shortest way to a refusal that is nobody else's fault.
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Present,
        },
        txn.schema_generation(),
    ));

    let err = txn.commit(&ctx).expect_err("the observation does not hold");
    assert!(matches!(err, CommitError::InvariantRefused { .. }));

    assert_eq!(
        engine.get(Partition::Node, b"node:refused").unwrap(),
        None,
        "a refused attempt applied none of its writes"
    );
    assert_eq!(
        engine
            .get(
                Partition::Adj,
                b"adj:TAGGED:out:\x00\x00\x00\x00\x00\x00\x00\x01"
            )
            .unwrap(),
        None,
        "nor any of its operands"
    );
    assert_eq!(
        engine.claim_registry().reserved_claims(),
        0,
        "and holds nothing that would refuse its own retry"
    );
}

/// A counter whose staged deltas leave i64 is refused at commit, not written
/// and met again in a compaction.
///
/// A counter operand carries no base, so nothing between here and the fold
/// can tell that the sum cannot exist. If the operand were written, the
/// caller would be told the write succeeded and the failure would surface in
/// a compaction, which has nobody to answer and would stop making progress on
/// that partition. The decision belongs where the deltas are assembled.
#[test]
fn a_counter_that_would_leave_the_range_is_refused_before_it_is_written() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"node:ovf", b"v").unwrap();
    txn.push_counter_delta(b"counter:hot", i64::MAX);
    txn.push_counter_delta(b"counter:hot", 1);

    let err = txn
        .commit(&ctx)
        .expect_err("a sum outside i64 cannot commit");
    assert!(
        matches!(err, CommitError::CounterOverflow { .. }),
        "expected CounterOverflow, got {err:?}"
    );

    // Nothing from the transaction reached the engine: the refusal is before
    // the durable promise, so the ordinary write in it is gone too.
    assert_eq!(
        engine.get(Partition::Node, b"node:ovf").unwrap(),
        None,
        "a refused commit must leave no write behind"
    );
    assert_eq!(
        engine.get(Partition::Counter, b"counter:hot").unwrap(),
        None,
        "and no counter operand"
    );
}

/// Adjacency operands staged in one transaction apply in the order they were
/// staged, not in an order the commit path chose.
///
/// Both operands of a remove-then-add pair carry the same commit timestamp, so
/// nothing downstream can reorder them back: whatever order the commit emits is
/// the order the merge operator sees and the only order the key will ever have.
/// A transaction that detaches an edge and reattaches it, which a MERGE or a
/// delete-then-create in one statement does, means the edge to be present at
/// the end.
#[test]
fn adjacency_operands_keep_the_order_they_were_staged_in() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    // Add, then remove: the member is gone at the end.
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.merge_adj_add(b"adj:T:out:gone", 7);
    txn.merge_adj_remove(b"adj:T:out:gone", 7);
    txn.commit(&ctx).expect("commit");

    let gone = engine.get(Partition::Adj, b"adj:T:out:gone").unwrap();
    let gone = gone.map(|v| PostingList::from_bytes(&v).unwrap());
    assert_eq!(
        gone.as_ref().map(|p| p.as_slice()).unwrap_or(&[]),
        &[] as &[u64],
        "add then remove leaves nothing"
    );

    // Remove, then add: the member is present at the end. The removal is of
    // something that was not there, which is exactly the shape a reattach
    // takes when the edge is written again in the same transaction.
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.merge_adj_remove(b"adj:T:out:kept", 7);
    txn.merge_adj_add(b"adj:T:out:kept", 7);
    txn.commit(&ctx).expect("commit");

    let kept = engine.get(Partition::Adj, b"adj:T:out:kept").unwrap();
    let kept = kept.map(|v| PostingList::from_bytes(&v).unwrap());
    assert_eq!(
        kept.as_ref().map(|p| p.as_slice()).unwrap_or(&[]),
        &[7],
        "remove then add leaves the member, because that is the order it was staged in"
    );
}

#[test]
fn put_then_get_reads_own_write() {
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"k1", b"v1").unwrap();
    // Read-your-own-writes from the buffer, before any flush.
    assert_eq!(
        txn.get(Partition::Node, b"k1").unwrap().as_deref(),
        Some(&b"v1"[..])
    );
}

#[test]
fn delete_buffers_tombstone_visible_to_own_read() {
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"k", b"v").unwrap();
    txn.delete(Partition::Node, b"k").unwrap();
    assert_eq!(txn.get(Partition::Node, b"k").unwrap(), None);
}

/// A transaction's snapshot reads, tracked and untracked, answer from what
/// was committed before the snapshot: a value, a delete, nothing written
/// after; its own writes shadow them; and a snapshot whose history the
/// engine no longer retains is refused rather than answered.
#[test]
fn snapshot_reads_answer_committed_state_and_refuse_collected_history() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut setup = mvcc_txn(&engine, &oracle);
    setup.put(Partition::Node, b"kept", b"v1").unwrap();
    setup.put(Partition::Node, b"gone", b"v1").unwrap();
    setup.commit(&ctx).expect("commit");
    let mut removal = mvcc_txn(&engine, &oracle);
    removal.delete(Partition::Node, b"gone").unwrap();
    removal.commit(&ctx).expect("commit");

    let mut txn = mvcc_txn(&engine, &oracle);
    let mut later = mvcc_txn(&engine, &oracle);
    later.put(Partition::Node, b"kept", b"after").unwrap();
    later.commit(&ctx).expect("commit");

    for read in [
        txn.get(Partition::Node, b"kept").unwrap(),
        txn.read_untracked(Partition::Node, b"kept").unwrap(),
    ] {
        assert_eq!(read.as_deref(), Some(&b"v1"[..]), "the snapshot's value");
    }
    assert_eq!(txn.get(Partition::Node, b"gone").unwrap(), None);
    assert_eq!(txn.read_untracked(Partition::Node, b"gone").unwrap(), None);
    txn.put(Partition::Node, b"kept", b"mine").unwrap();
    txn.put(Partition::Node, b"gone", b"back").unwrap();
    assert_eq!(
        txn.read_untracked(Partition::Node, b"kept")
            .unwrap()
            .as_deref(),
        Some(&b"mine"[..])
    );
    assert_eq!(
        txn.get(Partition::Node, b"gone").unwrap().as_deref(),
        Some(&b"back"[..])
    );
    txn.delete(Partition::Node, b"kept").unwrap();
    assert_eq!(txn.get(Partition::Node, b"kept").unwrap(), None);
    assert_eq!(txn.read_untracked(Partition::Node, b"kept").unwrap(), None);

    // A snapshot below the retention watermark: nothing retains its history.
    engine.set_retention_window(std::time::Duration::ZERO);
    engine.advance_gc_watermark();
    let collected = 1;
    let mut old = Transaction::new(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(collected),
        Some(collected),
    );
    assert!(matches!(
        old.get(Partition::Node, b"kept"),
        Err(StorageError::SnapshotOutsideRetention { .. })
    ));
    assert!(matches!(
        old.read_untracked(Partition::Node, b"kept"),
        Err(StorageError::SnapshotOutsideRetention { .. })
    ));
}

#[test]
fn get_absent_key_returns_none() {
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    assert_eq!(txn.get(Partition::Node, b"missing").unwrap(), None);
}

#[test]
fn reads_leave_no_occ_scope() {
    // Reads are not conflict-tracked at the default level: commit validates
    // the WRITE set, so tracking every read would be per-read work feeding a
    // check that never runs. The scope stays unmaterialised until FOR UPDATE
    // or the serializable level asks for it.
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.get(Partition::Node, b"r1").unwrap();
    txn.get(Partition::EdgeProp, b"r2").unwrap();
    assert!(
        txn.occ_scope.is_none(),
        "plain reads must not materialise a scope"
    );
    // Writing and reading back one's own write does not change that.
    txn.put(Partition::Node, b"w1", b"v").unwrap();
    txn.get(Partition::Node, b"w1").unwrap();
    assert!(txn.occ_scope.is_none());
}

#[test]
fn into_state_resume_preserves_buffer_occ_and_read_ts() {
    // The interactive-transaction park/resume cycle: a
    // transaction's progress survives being parked as TransactionState
    // and rebuilt with fresh engine/oracle borrows.
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    let read_ts = txn.read_ts();
    txn.put(Partition::Node, b"k1", b"v1").unwrap();
    txn.delete(Partition::Node, b"k2").unwrap();
    txn.get(Partition::Node, b"r1").unwrap();
    let occ_before = txn.occ_scope.as_ref().map(|s| s.tracked_count());

    // Park and rebuild.
    let state = txn.into_state();
    let mut resumed = Transaction::resume(&engine, Some(&oracle), state);

    // read_ts pinned (repeatable read across statements).
    assert_eq!(resumed.read_ts(), read_ts);
    // Buffered write + tombstone survive (read-your-own-writes still works).
    assert_eq!(
        resumed.get(Partition::Node, b"k1").unwrap().as_deref(),
        Some(&b"v1"[..])
    );
    assert_eq!(resumed.get(Partition::Node, b"k2").unwrap(), None);
    // The (unmaterialised) OCC scope state survives the park/resume cycle:
    // reads do not create one on either side of the boundary.
    resumed.get(Partition::Node, b"r1").unwrap();
    assert_eq!(
        resumed.occ_scope.as_ref().map(|s| s.tracked_count()),
        occ_before,
    );
    assert!(occ_before.is_none());
}

/// A range removal staged by a transaction lands with its commit and not
/// before, in one unit with its point writes elsewhere, and survives the
/// transaction being parked between statements.
#[test]
fn a_staged_range_removal_lands_with_the_commit() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    engine.put(Partition::Idx, b"idx:a:1", b"").unwrap();
    engine.put(Partition::Idx, b"idx:a:2", b"").unwrap();
    engine.put(Partition::Idx, b"idx:b:1", b"").unwrap();

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.remove_range(Partition::Idx, b"idx:a:", b"idx:a;")
        .unwrap();
    txn.put(Partition::Schema, b"schema:idx:a", b"gone")
        .unwrap();
    assert!(
        engine.get(Partition::Idx, b"idx:a:1").unwrap().is_some(),
        "nothing is removed before the commit"
    );
    let mut txn = Transaction::resume(&engine, Some(&oracle), txn.into_state());
    txn.commit(&ctx).expect("commit");

    assert!(engine.get(Partition::Idx, b"idx:a:1").unwrap().is_none());
    assert!(engine.get(Partition::Idx, b"idx:a:2").unwrap().is_none());
    assert!(
        engine.get(Partition::Idx, b"idx:b:1").unwrap().is_some(),
        "a key outside the range stays"
    );
    assert!(
        engine
            .get(Partition::Schema, b"schema:idx:a")
            .unwrap()
            .is_some()
    );
}

/// A transaction whose only effect is a range removal is a writing commit,
/// not a read-only one.
#[test]
fn a_commit_of_only_a_range_removal_writes() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    engine.put(Partition::Idx, b"idx:a:1", b"").unwrap();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.remove_range(Partition::Idx, b"idx:a:", b"idx:a;")
        .unwrap();
    txn.commit(&ctx).expect("commit");
    assert!(engine.get(Partition::Idx, b"idx:a:1").unwrap().is_none());
}

/// The keys and values a partition holds under `prefix`, in key order.
fn stored_under(engine: &StorageEngine, part: Partition, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    engine
        .prefix_scan(part, prefix)
        .unwrap()
        .map(|guard| {
            let (key, value) = guard.into_inner().unwrap();
            (key.to_vec(), value.to_vec())
        })
        .collect()
}

/// A write keyed by its commit lands under its prefix followed by the
/// commit's timestamp, with the commit and not before, and survives the
/// transaction being parked between statements. A prefix written twice by
/// one attempt is one record holding the last value: one commit states one
/// thing under it. A commit of nothing else is a writing commit.
#[test]
fn a_stamped_write_lands_under_its_commit() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put_stamped(Partition::NodeHistory, b"h:1:", b"first")
        .unwrap();
    txn.put_stamped(Partition::NodeHistory, b"h:2:", b"other")
        .unwrap();
    txn.put_stamped(Partition::NodeHistory, b"h:1:", b"last")
        .unwrap();
    assert!(
        stored_under(&engine, Partition::NodeHistory, b"h:").is_empty(),
        "nothing lands before the commit"
    );
    let mut txn = Transaction::resume(&engine, Some(&oracle), txn.into_state());
    let committed = txn
        .commit(&ctx)
        .expect("commit")
        .commit_ts
        .expect("a commit timestamp")
        .as_raw()
        .to_be_bytes();

    let stamped = |prefix: &[u8]| [prefix, &committed[..]].concat();
    assert_eq!(
        stored_under(&engine, Partition::NodeHistory, b"h:"),
        [
            (stamped(b"h:1:"), b"last".to_vec()),
            (stamped(b"h:2:"), b"other".to_vec()),
        ]
    );
}

/// Two commits writing one prefix keyed by their commits never conflict,
/// even while both are open at once, and leave one record each: what each
/// stated stays apart from what the other did.
#[test]
fn stamped_writes_of_one_prefix_keep_each_commit() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut first = mvcc_txn(&engine, &oracle);
    let mut second = mvcc_txn(&engine, &oracle);
    first
        .put_stamped(Partition::NodeHistory, b"h:1:", b"a")
        .unwrap();
    second
        .put_stamped(Partition::NodeHistory, b"h:1:", b"b")
        .unwrap();
    let a = first.commit(&ctx).expect("first").commit_ts.unwrap();
    let b = second.commit(&ctx).expect("second").commit_ts.unwrap();
    assert_ne!(a, b);
    let stored = stored_under(&engine, Partition::NodeHistory, b"h:1:");
    assert_eq!(stored.len(), 2, "{stored:?}");
    let value_at = |ts: Timestamp| {
        stored
            .iter()
            .find(|(key, _)| key.ends_with(&ts.as_raw().to_be_bytes()))
            .map(|(_, value)| value.clone())
    };
    assert_eq!(value_at(a), Some(b"a".to_vec()));
    assert_eq!(value_at(b), Some(b"b".to_vec()));
}

/// An attempt reads back what it staged keyed by its commit under one
/// prefix, in key order and nothing outside it, though a read of the store
/// does not show it; a withdrawn record is neither read back nor committed.
#[test]
fn an_attempt_reads_back_and_withdraws_its_stamped_writes() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put_stamped(Partition::NodeHistory, b"h:1:b", b"b")
        .unwrap();
    txn.put_stamped(Partition::NodeHistory, b"h:1:a", b"a")
        .unwrap();
    txn.put_stamped(Partition::NodeHistory, b"h:2:a", b"other")
        .unwrap();
    txn.put_stamped(Partition::Schema, b"h:1:c", b"elsewhere")
        .unwrap();
    let staged: Vec<_> = txn
        .staged_stamped(Partition::NodeHistory, b"h:1:")
        .map(|(k, v)| (k.to_vec(), v.to_vec()))
        .collect();
    assert_eq!(
        staged,
        [
            (b"h:1:a".to_vec(), b"a".to_vec()),
            (b"h:1:b".to_vec(), b"b".to_vec()),
        ]
    );

    assert!(txn.unstage_stamped(Partition::NodeHistory, b"h:1:a"));
    assert!(!txn.unstage_stamped(Partition::NodeHistory, b"h:1:a"));
    assert_eq!(
        txn.staged_stamped(Partition::NodeHistory, b"h:1:").count(),
        1
    );
    let committed = txn
        .commit(&ctx)
        .expect("commit")
        .commit_ts
        .expect("a commit timestamp")
        .as_raw()
        .to_be_bytes();
    assert_eq!(
        stored_under(&engine, Partition::NodeHistory, b"h:1:"),
        [([&b"h:1:b"[..], &committed[..]].concat(), b"b".to_vec())]
    );
}

/// A transaction writing straight to the engine commits at no timestamp,
/// so a write keyed by its commit is refused and nothing is written.
#[test]
fn a_stamped_write_needs_a_commit_timestamp() {
    let (engine, _oracle, _d) = test_engine();
    let mut txn = Transaction::new(&engine, None, Timestamp::ZERO, None);
    assert!(matches!(
        txn.put_stamped(Partition::NodeHistory, b"h:1:", b"a"),
        Err(StorageError::NoCommitTimestamp)
    ));
    assert!(stored_under(&engine, Partition::NodeHistory, b"h:").is_empty());
}

/// Commit `prefix` keyed by its commit in its own transaction.
fn commit_stamped(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    prefix: &[u8],
) -> Result<CommitOutcome, CommitError> {
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut txn = mvcc_txn(engine, oracle);
    txn.put_stamped(Partition::NodeHistory, prefix, b"state")
        .unwrap();
    txn.commit(&ctx)
}

/// A store with no deployment founds one with its first history, before the
/// history is visible, and keeps it: a later history commit binds nothing
/// new, and the record is the one every reader of the binding finds.
#[test]
fn the_first_history_founds_the_domain_once() {
    use crate::engine::metadata::{bound_deployment, recorded_deployment};
    let (engine, oracle, _d) = test_engine();
    assert_eq!(bound_deployment(&engine).unwrap(), None);
    commit_stamped(&engine, &oracle, b"h:1:").expect("first history");
    let founded = recorded_deployment(&engine)
        .unwrap()
        .expect("founded with the first history");
    assert_eq!(bound_deployment(&engine).unwrap(), Some(founded));
    commit_stamped(&engine, &oracle, b"h:2:").expect("second history");
    assert_eq!(recorded_deployment(&engine).unwrap(), Some(founded));
}

/// A member enrolled in a deployment whose record has not reached it binds
/// its history to that deployment: it founds nothing, minting no
/// replacement, and the group's own record reaches it through the log.
#[test]
fn an_enrolled_store_binds_history_to_its_enrollment() {
    use crate::engine::metadata::{bound_deployment, recorded_deployment};
    use coordinode_core::group::{DeploymentId, ENROLLED_DEPLOYMENT_KEY};
    let (engine, oracle, _d) = test_engine();
    let enrolled = DeploymentId([7; 16]);
    engine
        .put(
            Partition::Deployment,
            ENROLLED_DEPLOYMENT_KEY,
            enrolled.as_bytes(),
        )
        .unwrap();
    commit_stamped(&engine, &oracle, b"h:1:").expect("history");
    assert_eq!(
        recorded_deployment(&engine).unwrap(),
        None,
        "nothing minted"
    );
    assert_eq!(bound_deployment(&engine).unwrap(), Some(enrolled));
    assert_eq!(
        stored_under(&engine, Partition::NodeHistory, b"h:").len(),
        1
    );
}

/// A store whose record and enrollment name different deployments has no
/// domain to bind history to: the commit is refused with both named, and
/// nothing of it applies, the binding records unchanged.
#[test]
fn a_conflicting_binding_refuses_history() {
    use coordinode_core::group::{DEPLOYMENT_KEY, DeploymentId, ENROLLED_DEPLOYMENT_KEY};
    let (engine, oracle, _d) = test_engine();
    let (recorded, enrolled) = (DeploymentId([1; 16]), DeploymentId([2; 16]));
    engine
        .put(Partition::Deployment, DEPLOYMENT_KEY, recorded.as_bytes())
        .unwrap();
    engine
        .put(
            Partition::Deployment,
            ENROLLED_DEPLOYMENT_KEY,
            enrolled.as_bytes(),
        )
        .unwrap();
    let refused = commit_stamped(&engine, &oracle, b"h:1:");
    assert!(
        matches!(
            refused,
            Err(CommitError::Storage(StorageError::DeploymentConflict {
                recorded: r,
                enrolled: e,
            })) if r == recorded && e == enrolled
        ),
        "{refused:?}"
    );
    assert!(stored_under(&engine, Partition::NodeHistory, b"h:").is_empty());
    assert_eq!(
        crate::engine::metadata::recorded_deployment(&engine).unwrap(),
        Some(recorded)
    );
}

/// A store whose binding was lost while its history was kept founds no new
/// domain over that history: the next history commit is refused, nothing
/// of it applies, and no binding is minted.
#[test]
fn a_lost_binding_is_not_refounded_over_history() {
    use coordinode_core::group::DEPLOYMENT_KEY;
    let (engine, oracle, _d) = test_engine();
    commit_stamped(&engine, &oracle, b"h:1:").expect("first history");
    engine
        .delete(Partition::Deployment, DEPLOYMENT_KEY)
        .unwrap();
    let refused = commit_stamped(&engine, &oracle, b"h:2:");
    assert!(
        matches!(
            refused,
            Err(CommitError::Storage(StorageError::HistoryDomainMissing))
        ),
        "{refused:?}"
    );
    assert_eq!(stored_under(&engine, Partition::NodeHistory, b"h:2:"), []);
    assert_eq!(
        crate::engine::metadata::bound_deployment(&engine).unwrap(),
        None
    );
}

/// The first history is journalled after the unit founding its domain, and
/// the two land in different trees: the history's can reach the disk while
/// the catalog's has not. A power cut at any write or sync of that tree's
/// persist, or after it, leaves on reopen the history with the domain it
/// was recorded under, never history without its domain, and the store
/// takes history again under that same domain.
#[test]
fn a_power_cut_in_the_first_history_never_leaves_it_without_its_domain() {
    use crate::engine::metadata::bound_deployment;
    use lsm_tree::fs::{CrashFs, Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};
    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    let mut reached = 0u64;
    for cut in [
        FaultOp::Open,
        FaultOp::Write,
        FaultOp::SyncAll,
        FaultOp::SyncData,
        FaultOp::Rename,
    ] {
        for k in 0.. {
            let dir = TempDir::new().expect("temp dir");
            let crash = Arc::new(CrashFs::new(StdFs));
            let faults = Arc::new(FaultInjector::new());
            let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]);
            config.fs = Some(Arc::new(FaultFs::with_injector(
                CrashFs::clone(&crash),
                Arc::clone(&faults),
            )));
            let oracle = Arc::new(TimestampOracle::new());
            // Journalled as an embedded store is: an acknowledged commit is
            // durable in its journal.
            let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open");
            commit_stamped(&engine, &oracle, b"h:1:").expect("first history");
            let founded = bound_deployment(&engine)
                .expect("binding")
                .expect("founded");
            // The history's tree is persisted alone, the catalog's left in
            // memory; the power goes at the k-th operation of the kind on
            // the history's files, and nothing past the last sync survives.
            faults.arm(
                FaultRule::new(cut, refuse)
                    .on_path(Partition::NodeHistory.name())
                    .skip(k),
            );
            let persisted = engine.persist_partition(Partition::NodeHistory);
            for op in [
                FaultOp::Open,
                FaultOp::Write,
                FaultOp::SyncAll,
                FaultOp::SyncData,
                FaultOp::Rename,
            ] {
                faults.arm(FaultRule::new(op, refuse));
            }
            drop(engine);
            faults.clear();
            crash.crash();

            let engine =
                StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("reopen");
            assert_eq!(
                stored_under(&engine, Partition::NodeHistory, b"h:").len(),
                1,
                "{cut:?} {k}: the acknowledged history was lost"
            );
            assert_eq!(
                bound_deployment(&engine).expect("binding"),
                Some(founded),
                "{cut:?} {k}: the history's domain"
            );
            commit_stamped(&engine, &oracle, b"h:2:").expect("history again");
            assert_eq!(
                bound_deployment(&engine).expect("binding"),
                Some(founded),
                "{cut:?} {k}: later history keeps the domain"
            );
            if persisted.is_ok() {
                // The cut lies past the persist's last operation of the kind.
                break;
            }
            reached += 1;
        }
    }
    assert!(reached > 0, "no operation of the history's persist was cut");
}

/// Concurrent first histories, each proposing its own candidate, bind one
/// domain: every commit succeeds and the record stays the first one landed.
#[test]
fn racing_first_histories_bind_one_domain() {
    let (engine, oracle, _d) = test_engine();
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|s| {
        for i in 0u8..8 {
            let (engine, oracle, barrier) = (&engine, &oracle, &barrier);
            s.spawn(move || {
                barrier.wait();
                commit_stamped(engine, oracle, &[b'h', b':', i, b':']).expect("history");
            });
        }
    });
    let founded = crate::engine::metadata::recorded_deployment(&engine)
        .unwrap()
        .expect("founded");
    assert_eq!(
        stored_under(&engine, Partition::NodeHistory, b"h:").len(),
        8
    );
    commit_stamped(&engine, &oracle, b"h:9:").expect("later history");
    assert_eq!(
        crate::engine::metadata::recorded_deployment(&engine).unwrap(),
        Some(founded)
    );
}

/// Keys recorded for a post-state check survive parking and are handed out
/// once, each once and in order however often and when it was recorded.
#[test]
fn post_state_checks_survive_parking_and_are_taken_once() {
    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.note_post_state_check(b"node:1");
    txn.note_post_state_check(b"node:2");
    let mut txn = Transaction::resume(&engine, Some(&oracle), txn.into_state());
    txn.note_post_state_check(b"node:1");
    let taken = txn.take_post_state_checks().unwrap();
    assert_eq!(taken, vec![b"node:1".to_vec(), b"node:2".to_vec()]);
    assert!(txn.take_post_state_checks().unwrap().is_empty());
}

/// The record of the rule the tests below settle, and the one it rests on.
const RULE: &[u8] = b"rule";
const GROUND: &[u8] = b"ground";

/// A transaction writing the node row `key` under the label `Doc`.
fn under_doc<'a>(
    engine: &'a StorageEngine,
    oracle: &'a TimestampOracle,
    key: &[u8],
) -> Transaction<'a> {
    let mut txn = mvcc_txn(engine, oracle);
    txn.note_label_schema_read("Doc", 0);
    txn.put(Partition::Node, key, b"v").expect("staged");
    txn
}

/// The rule of `Doc` with `value`, resting on [`GROUND`] as it stands.
fn rule_of_doc(engine: &StorageEngine, txn: &Transaction<'_>, value: &[u8]) -> SettledRule {
    let ground = engine
        .record_condition(Partition::Schema, GROUND)
        .expect("read")
        .expect("stored");
    SettledRule {
        record: (Partition::Idx, RULE.to_vec()),
        value: value.to_vec(),
        rests_on: vec![(Partition::Schema, GROUND.to_vec(), ground)],
        scope: txn.label_schema_scope("Doc"),
    }
}

/// The first of `scopes` whose rules changing leaves those of `Doc` standing:
/// two scopes may share a slot, and a writer is then judged once more.
fn elsewhere(
    engine: &StorageEngine,
    scopes: impl Iterator<Item = coordinode_core::txn::invariant::ClaimScope>,
) -> coordinode_core::txn::invariant::ClaimScope {
    let pending = engine.pending_commits();
    let doc = coordinode_core::txn::invariant::ClaimScope::LabelSchema {
        namespace: engine.namespace(),
        label: "Doc".into(),
    };
    scopes
        .into_iter()
        .find(|scope| {
            let under = pending.judging_rules();
            pending.change_judging_rules(scope);
            !pending.is_outdated(&crate::engine::pending::Judged {
                under,
                changed: &|versions| versions.changed_since(&doc, under),
            })
        })
        .expect("one of many")
}

/// The nodes a transaction leaves are judged again when the rules of a label
/// it writes under changed since it began, once and all of them, whether it
/// read the label's schema or binds the label itself; rules changed for
/// another label, or for the label of that name in another namespace, have
/// it judged by nobody. What the judge refuses is the commit's answer, with
/// nothing applied.
#[test]
fn a_commit_is_judged_again_only_by_rules_changed_where_it_writes() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::txn::invariant::ClaimScope;

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let pending = engine.pending_commits();
    let namespace = engine.namespace();
    let doc = ClaimScope::LabelSchema {
        namespace,
        label: "Doc".into(),
    };
    let other_label = elsewhere(
        &engine,
        (0..).map(|n| ClaimScope::LabelSchema {
            namespace,
            label: format!("Other{n}"),
        }),
    );
    let other_namespace = elsewhere(
        &engine,
        (1..)
            .map(crate::engine::scope::NamespaceId::from_raw)
            .filter(|other| *other != namespace)
            .map(|namespace| ClaimScope::LabelSchema {
                namespace,
                label: "Doc".into(),
            }),
    );
    let row = |id| encode_node_key(1, NodeId::from_raw(id));

    for (what, id, changed, judged) in [
        ("another label", 1, &other_label, Vec::new()),
        ("another namespace", 2, &other_namespace, Vec::new()),
        ("its own label", 3, &doc, vec![vec![row(3)]]),
    ] {
        let mut txn = under_doc(&engine, &oracle, &row(id));
        pending.change_judging_rules(changed);
        let mut judgings = Vec::new();
        txn.commit_judged(&ctx, &mut |_: &mut Transaction<'_>, keys| {
            judgings.push(keys);
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(judgings, judged, "{what}");
        assert!(
            engine.get(Partition::Node, &row(id)).unwrap().is_some(),
            "{what}"
        );
    }

    // It binds the name itself and has read no schema of it.
    let mut txn = mvcc_txn(&engine, &oracle);
    let binding = encode_label_current_revision_key("Doc");
    txn.put(Partition::Schema, &binding, b"new")
        .expect("staged");
    txn.put(Partition::Node, &row(4), b"v").expect("staged");
    pending.change_judging_rules(&doc);
    let refused = txn
        .commit_judged(&ctx, &mut |_: &mut Transaction<'_>, _| {
            Err(CommitError::InvariantRefused {
                reason: "not under these rules".into(),
            })
        })
        .expect_err("the judge refuses");
    assert!(
        matches!(&refused, CommitError::InvariantRefused { reason } if reason == "not under these rules"),
        "{refused:?}"
    );
    assert_eq!(engine.get(Partition::Node, &row(4)).unwrap(), None);
    assert_eq!(engine.get(Partition::Schema, &binding).unwrap(), None);
}

/// Rules changed while the judge looks at the nodes have them judged once
/// more: nothing between a judging and the admission goes unseen.
#[test]
fn rules_changed_during_a_judging_have_it_repeated() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let mut txn = under_doc(&engine, &oracle, b"node:1");
    let doc = txn.label_schema_scope("Doc");
    engine.pending_commits().change_judging_rules(&doc);
    let mut judgings = 0;
    txn.commit_judged(&ctx, &mut |_: &mut Transaction<'_>, keys| {
        assert_eq!(keys, [b"node:1".to_vec()]);
        judgings += 1;
        if judgings == 1 {
            engine.pending_commits().change_judging_rules(&doc);
        }
        Ok(())
    })
    .expect("judged by the rules in force");
    assert_eq!(judgings, 2);
}

/// Once rules changed, the check before the commit is given every node row
/// the transaction leaves beside those recorded for it, each once: a version
/// of a temporal node by its own key, and neither the other records kept
/// with the versions nor a row it removes.
#[test]
fn changed_rules_add_every_row_left_to_those_recorded() {
    use coordinode_core::graph::node::{NodeId, encode_node_key, encode_temporal_node_key};
    let (engine, oracle, _d) = test_engine();
    let node = encode_node_key(1, NodeId::from_raw(1));
    let version = encode_temporal_node_key(1, NodeId::from_raw(2), 1000);
    let recorded = encode_temporal_node_key(1, NodeId::from_raw(3), 1000);
    let removed = encode_node_key(1, NodeId::from_raw(4));

    let mut txn = under_doc(&engine, &oracle, &node);
    txn.put(Partition::NodeHistory, &version, b"v")
        .expect("staged");
    txn.put(Partition::NodeHistory, b"timeline", b"v")
        .expect("staged");
    txn.delete(Partition::Node, &removed).expect("staged");
    txn.note_post_state_check(&recorded);
    txn.note_post_state_check(&node);
    engine
        .pending_commits()
        .change_judging_rules(&txn.label_schema_scope("Doc"));
    let mut expected = vec![node, version, recorded];
    expected.sort_unstable();
    assert_eq!(txn.take_post_state_checks().unwrap(), expected);
    assert!(
        txn.take_post_state_checks().unwrap().is_empty(),
        "the rules stand since"
    );
}

/// The keys a repeated judging looks at are paid for before they are copied:
/// without room for them the judging is refused, the keys recorded stay for
/// a later one, and what one judging held is given back to the next, however
/// many there are.
#[test]
fn a_repeated_judging_is_paid_for_and_holds_what_one_does() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let (engine, oracle, _d) = test_engine();
    let budget = Arc::new(QueryBudget::new(1 << 20));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    txn.note_label_schema_read("Doc", 0);
    let rows = 100;
    for id in 0..rows {
        txn.put(Partition::Node, format!("node:{id:03}").as_bytes(), b"v")
            .expect("staged");
    }
    txn.note_post_state_check(b"node:recorded");
    let doc = txn.label_schema_scope("Doc");
    let staged = budget.memory_used();
    let places = |count: usize| (count * core::mem::size_of::<Vec<u8>>()) as u64;
    // What the statement goes on paying for: all of it but the places the
    // recorded key is moved from.
    let kept = staged - places(txn.post_state_checks.capacity());
    let written = (rows * "node:000".len()) as u64;

    engine.pending_commits().change_judging_rules(&doc);
    let mut rest = budget.empty_charge();
    rest.grow(budget.memory_limit() - staged).expect("the rest");
    assert!(matches!(
        txn.take_post_state_checks(),
        Err(BudgetStop::Memory { .. })
    ));
    drop(rest);
    assert_eq!(budget.memory_used(), staged, "nothing kept by the refusal");

    let keys = txn.take_post_state_checks().expect("there is room");
    assert_eq!(keys.len(), 101);
    assert!(keys.contains(&b"node:recorded".to_vec()));
    assert_eq!(budget.memory_used(), kept + places(rows + 1) + written);
    // As its caller does, before the next judging gives their charge back.
    drop(keys);
    for _ in 0..10 {
        engine.pending_commits().change_judging_rules(&doc);
        assert_eq!(txn.take_post_state_checks().expect("room").len(), rows);
        assert_eq!(budget.memory_used(), kept + places(rows) + written);
    }
    drop(txn);
    assert_eq!(budget.memory_used(), kept, "given back with the attempt");
}

/// A key joining those recorded where there is a place for it is paid for
/// alone: with room for its bytes the judging runs, with a byte less it is
/// refused. Charged for a whole new list, it was refused with room enough.
#[test]
fn a_key_with_a_place_for_it_is_paid_for_without_one() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let (engine, oracle, _d) = test_engine();
    let budget = Arc::new(QueryBudget::new(1 << 20));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    txn.note_label_schema_read("Doc", 0);
    let written = b"node:written";
    txn.put(Partition::Node, written, b"v").expect("staged");
    txn.note_post_state_check(b"node:recorded");
    assert!(txn.post_state_checks.capacity() > 1, "a place is left");
    let staged = budget.memory_used();
    engine
        .pending_commits()
        .change_judging_rules(&txn.label_schema_scope("Doc"));

    let bytes = written.len() as u64;
    let mut rest = budget.empty_charge();
    rest.grow(budget.memory_limit() - staged - bytes + 1)
        .expect("the rest");
    assert!(matches!(
        txn.take_post_state_checks(),
        Err(BudgetStop::Memory { .. })
    ));
    rest.shrink(1);
    let keys = txn.take_post_state_checks().expect("room for the key");
    assert_eq!(keys, [b"node:recorded".to_vec(), written.to_vec()]);
    drop(keys);
    drop(rest);
    assert_eq!(budget.memory_used(), staged + bytes);
    drop(txn);
    assert_eq!(budget.memory_used(), staged, "given back with the attempt");
}

/// Any number of keys recorded in any order is handed out in order and each
/// once, whether they come sorted, reversed, mixed or all the same; and a
/// statement stopped while they are put in order leaves them recorded, with
/// what paid for them, for the next to take.
#[test]
fn many_recorded_keys_are_ordered_within_the_statement() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    const KEYS: usize = 20_000;
    let (engine, oracle, _d) = test_engine();
    let key = |n: usize| format!("node:{n:06}").into_bytes();
    let expected: Vec<Vec<u8>> = (0..KEYS).map(key).collect();
    // Coprime with the count: each key once, far from its neighbours.
    let mixed = |n: usize| n * 7_919 % KEYS;
    for (what, order, expected) in [
        ("sorted", &(|n| n) as &dyn Fn(usize) -> usize, &expected[..]),
        ("reversed", &|n| KEYS - 1 - n, &expected),
        ("mixed", &mixed, &expected),
        ("the same", &|_| 0, &expected[..1]),
    ] {
        let budget = Arc::new(QueryBudget::new(1 << 30));
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.charge_writes_to(Some(budget));
        for n in 0..KEYS {
            txn.note_post_state_check(&key(order(n)));
        }
        assert_eq!(txn.take_post_state_checks().unwrap(), expected, "{what}");
        assert!(txn.take_post_state_checks().unwrap().is_empty(), "{what}");
    }

    let cancel = CancelFlag::new();
    let budget = Arc::new(QueryBudget::new(1 << 30).with_cancel(cancel.clone()));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    for n in 0..KEYS {
        txn.note_post_state_check(&key(mixed(n)));
    }
    let recorded = budget.memory_used();
    cancel.cancel();
    assert_eq!(
        txn.take_post_state_checks().unwrap_err(),
        BudgetStop::Cancelled
    );
    assert_eq!(txn.post_state_checks.len(), KEYS, "they stay recorded");
    assert_eq!(budget.memory_used(), recorded);
}

/// Of two transactions settling one rule the first to commit settles it: the
/// other is judged again by what that one left and commits its own rows
/// without a retry. The rule lands with the rows that settle it and is never
/// written over. A transaction rolled back settles nothing.
#[test]
fn a_rule_is_settled_by_the_first_to_commit() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    engine.put(Partition::Schema, GROUND, b"1").expect("ground");
    let settling = |key: &[u8], value: &[u8]| {
        let mut txn = under_doc(&engine, &oracle, key);
        let rule = rule_of_doc(&engine, &txn, value);
        txn.settle_rule(rule).expect("unmetered");
        txn
    };
    let settled = || engine.get(Partition::Idx, RULE).unwrap();
    let refuse_judging = |_: &mut Transaction<'_>, _: Vec<Vec<u8>>| -> Result<(), CommitError> {
        panic!("its rules stand")
    };

    drop(settling(b"gone", b"0"));
    assert_eq!(settled(), None);
    let mut first = settling(b"node:1", b"1");
    let mut second = settling(b"node:2", b"2");
    first
        .commit_judged(&ctx, &mut { refuse_judging })
        .expect("nobody settled it");
    assert_eq!(settled().as_deref(), Some(&b"1"[..]));

    let mut judgings = 0;
    second
        .commit_judged(&ctx, &mut |_: &mut Transaction<'_>, _| {
            judgings += 1;
            assert_eq!(settled().as_deref(), Some(&b"1"[..]));
            Ok(())
        })
        .expect("judged by the rule settled");
    assert_eq!(judgings, 1);
    assert_eq!(settled().as_deref(), Some(&b"1"[..]), "not written over");
    assert!(engine.get(Partition::Node, b"node:2").unwrap().is_some());
}

/// A rule rests on a record as it was read: that one written again before
/// the commit, the transaction is judged again, and one nobody judges is
/// refused as a conflict with nothing applied.
#[test]
fn a_rule_whose_ground_moved_is_judged_again() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    for judged in [false, true] {
        engine.put(Partition::Schema, GROUND, b"1").expect("ground");
        let mut txn = under_doc(&engine, &oracle, b"node:1");
        let rule = rule_of_doc(&engine, &txn, b"1");
        txn.settle_rule(rule).expect("unmetered");
        engine.put(Partition::Schema, GROUND, b"2").expect("moved");
        if !judged {
            let refused = txn.commit(&ctx).expect_err("nobody judges it");
            assert!(matches!(refused, CommitError::Conflict(_)), "{refused:?}");
            assert_eq!(engine.get(Partition::Node, b"node:1").unwrap(), None);
            assert_eq!(engine.get(Partition::Idx, RULE).unwrap(), None);
            continue;
        }
        let mut judgings = 0;
        txn.commit_judged(&ctx, &mut |txn: &mut Transaction<'_>, _| {
            judgings += 1;
            let rule = rule_of_doc(&engine, txn, b"2");
            txn.settle_rule(rule).map_err(CommitError::Budget)
        })
        .expect("judged by the ground as it stands");
        assert_eq!(judgings, 1);
        assert_eq!(
            engine.get(Partition::Idx, RULE).unwrap().as_deref(),
            Some(&b"2"[..])
        );
    }
}

/// A commit settling a rule another commit holds the record of waits for that
/// one to end, whatever it does about overlaps of its own keys, and lands
/// without a retry when the holder leaves nothing. It is let go by its
/// command's cancellation, and by the overlap wait it was given, a wait of
/// nothing among them; nothing of it is applied then.
#[test]
fn a_commit_waits_for_the_holder_of_its_rule_within_its_own_bounds() {
    use crate::engine::pending::{AdmissionWait, EffectOwner, Footprint};
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    engine.put(Partition::Schema, GROUND, b"1").expect("ground");
    // Holds the record as a writer of it, or as one conditioned on it does.
    let hold = |writes: bool| {
        let record = vec![(engine.tree_id(Partition::Idx), RULE.to_vec())];
        let (scope, guards) = if writes {
            (record, Vec::new())
        } else {
            (Vec::new(), record)
        };
        engine
            .pending_commits()
            .admit(
                || oracle.next().as_raw(),
                scope,
                guards,
                (EffectOwner::Shared, Footprint::Unknown),
                AdmissionWait::Refuse,
                None,
            )
            .expect("nothing holds it")
            .1
    };
    let commit = |key: &[u8], wait: Option<std::time::Duration>, budget: Option<QueryBudget>| {
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        let mut txn = under_doc(&engine, &oracle, key);
        txn.charge_writes_to(budget.map(Arc::new));
        if let Some(wait) = wait {
            txn.wait_for_overlapping_commits(wait);
        }
        let rule = rule_of_doc(&engine, &txn, b"1");
        txn.settle_rule(rule).expect("there is room");
        txn.commit_judged(&ctx, &mut |_: &mut Transaction<'_>, _| Ok(()))
            .map(|_| ())
    };
    let nothing_of = |key: &[u8]| {
        assert_eq!(engine.get(Partition::Node, key).unwrap(), None);
        assert_eq!(engine.get(Partition::Idx, RULE).unwrap(), None);
    };

    for writes in [true, false] {
        let _holder = hold(writes);
        for wait in [0, 50] {
            let wait = std::time::Duration::from_millis(wait);
            let refused = commit(b"bounded", Some(wait), None).expect_err("the holder stands");
            assert!(matches!(refused, CommitError::Conflict(_)), "{refused:?}");
            nothing_of(b"bounded");
        }
    }

    let holder = hold(true);
    let cancel = CancelFlag::new();
    std::thread::scope(|s| {
        let budget = QueryBudget::new(1 << 20).with_cancel(cancel.clone());
        let waiter = s.spawn(|| commit(b"cancelled", None, Some(budget)));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!waiter.is_finished(), "the holder stands");
        cancel.cancel();
        let refused = waiter.join().expect("waiter").expect_err("cancelled");
        assert!(
            matches!(refused, CommitError::Budget(BudgetStop::Cancelled)),
            "{refused:?}"
        );
    });
    nothing_of(b"cancelled");

    std::thread::scope(|s| {
        let waiter = s.spawn(|| commit(b"landed", None, None));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!waiter.is_finished(), "the holder stands");
        drop(holder);
        waiter.join().expect("waiter").expect("nothing was settled");
    });
    assert!(engine.get(Partition::Node, b"landed").unwrap().is_some());
    assert_eq!(
        engine.get(Partition::Idx, RULE).unwrap().as_deref(),
        Some(&b"1"[..])
    );
}

#[test]
fn prefix_scan_overlays_buffer_over_snapshot() {
    let (engine, oracle, _d) = test_engine();
    // Seed a committed row directly.
    engine.put(Partition::Node, b"p:a", b"old").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    // Buffer overrides the committed value and adds a new key.
    txn.put(Partition::Node, b"p:a", b"new").unwrap();
    txn.put(Partition::Node, b"p:b", b"b").unwrap();
    let mut got = txn.prefix_scan(Partition::Node, b"p:").unwrap();
    got.sort();
    assert_eq!(
        got,
        vec![
            (b"p:a".to_vec(), b"new".to_vec()),
            (b"p:b".to_vec(), b"b".to_vec()),
        ]
    );
}

/// The scan returns stored and own rows interleaved in key order, as one
/// view: readers group consecutive keys (one node's versions), so an own row
/// out of place splits or reorders what belongs together. Many keys, so a
/// hash-ordered buffer cannot pass by chance.
#[test]
fn prefix_scan_returns_stored_and_own_rows_in_key_order() {
    let (engine, oracle, _d) = test_engine();
    for i in (0..64u32).step_by(2) {
        engine
            .put(Partition::Node, format!("p:{i:03}").as_bytes(), b"stored")
            .unwrap();
    }
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    // Own rows between, on and after the stored ones.
    for i in (1..64u32).step_by(2).chain([10, 20, 70, 71]) {
        txn.put(Partition::Node, format!("p:{i:03}").as_bytes(), b"own")
            .unwrap();
    }
    let got = txn.prefix_scan(Partition::Node, b"p:").unwrap();
    let keys: Vec<&[u8]> = got.iter().map(|(k, _)| k.as_slice()).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(keys, sorted, "one row per key, in key order");
    assert_eq!(got.len(), 66, "32 stored + 32 own + 2 own past the end");
    for (key, value) in &got {
        let i: u32 = std::str::from_utf8(&key[2..]).unwrap().parse().unwrap();
        let expected: &[u8] = if i.is_multiple_of(2) && i != 10 && i != 20 && i < 64 {
            b"stored"
        } else {
            b"own"
        };
        assert_eq!(value.as_slice(), expected, "key {i}");
    }
}

/// A row this transaction deleted is gone for its scans as for its point
/// reads: a scan that still listed it would hand a later statement a row
/// the transaction already removed.
#[test]
fn prefix_scan_hides_a_row_the_transaction_deleted() {
    let (engine, oracle, _d) = test_engine();
    engine.put(Partition::Node, b"p:x", b"v").unwrap();
    engine.put(Partition::Node, b"p:y", b"w").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    txn.delete(Partition::Node, b"p:x").unwrap();
    // A key deleted that storage never held hides nothing and adds nothing.
    txn.delete(Partition::Node, b"p:z").unwrap();
    assert_eq!(txn.get(Partition::Node, b"p:x").unwrap(), None);
    assert_eq!(
        txn.prefix_scan(Partition::Node, b"p:").unwrap(),
        vec![(b"p:y".to_vec(), b"w".to_vec())]
    );
}

/// The visiting scan hands on exactly the rows the collecting scan returns,
/// in the same order: own rows between, on and after stored ones, and own
/// deletes hiding stored rows. It is the same view, only not held.
#[test]
fn prefix_for_each_sees_what_prefix_scan_returns() {
    use coordinode_core::budget::{DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};
    let (engine, oracle, _d) = test_engine();
    for i in (0..64u32).step_by(2) {
        engine
            .put(Partition::Node, format!("p:{i:03}").as_bytes(), b"stored")
            .unwrap();
    }
    engine.put(Partition::Node, b"q:other", b"x").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    for i in (1..64u32).step_by(2).chain([10, 20, 70, 71]) {
        txn.put(Partition::Node, format!("p:{i:03}").as_bytes(), b"own")
            .unwrap();
    }
    txn.delete(Partition::Node, b"p:004").unwrap();
    txn.delete(Partition::Node, b"p:099").unwrap();

    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let mut seen = Vec::new();
    txn.prefix_for_each(Partition::Node, b"p:", &budget, |k, v| {
        seen.push((k.to_vec(), v.to_vec()));
        Ok::<(), StorageScanError>(())
    })
    .unwrap();
    assert_eq!(seen, txn.prefix_scan(Partition::Node, b"p:").unwrap());
    assert_eq!(seen.len(), 65, "66 rows less the one deleted");
    assert_eq!(budget.memory_used(), 0, "nothing is held after the scan");
    assert!(budget.memory_peak() > 0, "each row was held while visited");
    assert!(budget.work_done() >= 65);
}

/// A range walk sees, for its range, what the prefix view sees: own rows
/// between, on and after stored ones, own deletes hiding stored rows, rows
/// outside the range left out, the end excluded; started mid-range it reads
/// from there, and a break stops it at once.
#[test]
fn range_for_each_sees_the_transactions_view_of_its_range() {
    use coordinode_core::budget::{DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};
    use core::ops::ControlFlow;
    let (engine, oracle, _d) = test_engine();
    for i in (0..64u32).step_by(2) {
        engine
            .put(Partition::Node, format!("p:{i:03}").as_bytes(), b"stored")
            .unwrap();
    }
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    for i in (1..64u32).step_by(2).chain([10, 20]) {
        txn.put(Partition::Node, format!("p:{i:03}").as_bytes(), b"own")
            .unwrap();
    }
    txn.delete(Partition::Node, b"p:004").unwrap();
    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let walk = |start: &[u8], end: &[u8], stop_after: usize| {
        let mut seen: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        txn.range_for_each(Partition::Node, start, end, &budget, |k, v| {
            seen.push((k.to_vec(), v.to_vec()));
            Ok::<_, StorageScanError>(if seen.len() == stop_after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })
        .unwrap();
        seen
    };
    let expected: Vec<(Vec<u8>, Vec<u8>)> = txn
        .prefix_scan(Partition::Node, b"p:")
        .unwrap()
        .into_iter()
        .filter(|(k, _)| k.as_slice() >= b"p:003".as_slice() && k.as_slice() < b"p:021".as_slice())
        .collect();
    assert_eq!(walk(b"p:003", b"p:021", usize::MAX), expected);
    assert!(
        expected.iter().all(|(k, _)| k.as_slice() != b"p:004"),
        "an own delete hides the stored row"
    );
    assert_eq!(
        expected
            .iter()
            .find(|(k, _)| k.as_slice() == b"p:010")
            .map(|(_, v)| v.as_slice()),
        Some(b"own".as_slice()),
        "an own write replaces the stored row"
    );
    assert_eq!(
        walk(b"p:003", b"p:021", 3),
        expected[..3].to_vec(),
        "a break stops it"
    );
    assert!(
        walk(b"p:021", b"p:003", usize::MAX).is_empty(),
        "an empty range"
    );
    assert!(
        walk(b"q:", b"r:", usize::MAX).is_empty(),
        "outside every row"
    );
}

/// A row larger than what is left of the budget stops the scan before it is
/// handed on, with the memory refusal, and leaves nothing held: the scan does
/// not return the rows it reached as if they were all.
#[test]
fn prefix_for_each_stops_at_the_memory_limit() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let (engine, oracle, _d) = test_engine();
    engine.put(Partition::Node, b"p:1", &[0u8; 64]).unwrap();
    engine.put(Partition::Node, b"p:2", &[0u8; 4096]).unwrap();
    engine.put(Partition::Node, b"p:3", &[0u8; 64]).unwrap();
    let txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    let budget = QueryBudget::new(1024);
    let mut seen = Vec::new();
    let result = txn.prefix_for_each(Partition::Node, b"p:", &budget, |k, _| {
        seen.push(k.to_vec());
        Ok::<(), StorageScanError>(())
    });
    assert!(
        matches!(
            result,
            Err(StorageScanError::Budget(BudgetStop::Memory {
                limit: 1024,
                ..
            }))
        ),
        "{result:?}"
    );
    assert_eq!(seen, vec![b"p:1".to_vec()], "stopped before the large row");
    assert_eq!(budget.memory_used(), 0);
}

/// A cancelled budget stops the scan at its next check, with the
/// cancellation, rather than reading the prefix to its end.
#[test]
fn prefix_for_each_stops_when_cancelled() {
    use coordinode_core::budget::{
        BudgetStop, CHECK_EVERY, DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget,
    };
    let (engine, oracle, _d) = test_engine();
    let rows = CHECK_EVERY * 3;
    for i in 0..rows {
        engine
            .put(Partition::Node, format!("p:{i:06}").as_bytes(), b"v")
            .unwrap();
    }
    let txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let mut seen = 0u64;
    let result = txn.prefix_for_each(Partition::Node, b"p:", &budget, |_, _| {
        seen += 1;
        if seen == 10 {
            budget.cancel();
        }
        Ok::<(), StorageScanError>(())
    });
    assert!(
        matches!(result, Err(StorageScanError::Budget(BudgetStop::Cancelled))),
        "{result:?}"
    );
    assert!(
        seen <= CHECK_EVERY,
        "stopped at the next check, after {seen}"
    );
}

/// The error a budgeted scan in these tests ends with.
#[derive(Debug)]
enum StorageScanError {
    #[allow(dead_code)]
    Storage(StorageError),
    Budget(coordinode_core::budget::BudgetStop),
}

impl From<StorageError> for StorageScanError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

impl From<coordinode_core::budget::BudgetStop> for StorageScanError {
    fn from(e: coordinode_core::budget::BudgetStop) -> Self {
        Self::Budget(e)
    }
}

#[test]
fn legacy_mode_writes_directly_no_buffer() {
    let (engine, _oracle, _d) = test_engine();
    // No oracle → legacy: put hits the engine immediately.
    let mut txn = Transaction::new(&engine, None, Timestamp::from_raw(0), None);
    txn.put(Partition::Node, b"lk", b"lv").unwrap();
    assert!(txn.is_mvcc().eq(&false));
    // Visible through a fresh engine read (not via buffer).
    assert_eq!(
        engine.get(Partition::Node, b"lk").unwrap().as_deref(),
        Some(&b"lv"[..])
    );
}

#[test]
fn prefix_scan_paged_walks_the_prefix_in_keyset_pages() {
    let (engine, oracle, _d) = test_engine();
    // Five committed rows under "p:", plus one outside it.
    for i in 0..5u8 {
        engine.put(Partition::Node, &[b'p', b':', i], &[i]).unwrap();
    }
    engine.put(Partition::Node, b"q:z", b"x").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );

    // Page in batches of two, resuming by keyset off the last key.
    let mut all = Vec::new();
    let mut resume: Option<Vec<u8>> = None;
    loop {
        let page = txn
            .prefix_scan_paged(&[Partition::Node], b"p:", resume.as_deref(), 2)
            .unwrap();
        all.extend(page.rows.clone());
        if page.exhausted {
            assert!(page.rows.len() <= 2);
            break;
        }
        assert_eq!(page.rows.len(), 2, "a non-final page is full");
        resume = page.last_key;
        assert!(resume.is_some());
    }

    // All five prefix rows, in key order, none from outside the prefix.
    assert_eq!(all.len(), 5);
    for (idx, (key, _)) in all.iter().enumerate() {
        assert_eq!(key, &vec![b'p', b':', idx as u8]);
    }
}

/// A page over two partitions gives their rows in one key order, at every
/// size of a page, charged or not, and one of them alone gives its own. Bug
/// prevented: each partition was read to a page of its own, and the two were
/// merged into a third.
#[test]
fn a_page_of_two_partitions_is_in_one_key_order() {
    use coordinode_core::budget::QueryBudget;
    let (engine, oracle, _d) = test_engine();
    let parts = [Partition::Schema, Partition::Idx];
    for (part, key) in [
        (0, b"p:a"),
        (1, b"p:b"),
        (1, b"p:c"),
        (0, b"p:d"),
        (1, b"p:e"),
        (0, b"o:z"),
        (1, b"q:a"),
    ] {
        engine.put(parts[part], key, key).unwrap();
    }
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    let budget = QueryBudget::new(1 << 20);
    let mut pages = |parts: &[Partition], limit: usize, charged: bool| {
        let mut keys = Vec::new();
        let mut resume: Option<Vec<u8>> = None;
        loop {
            let after = resume.as_deref();
            let page = if charged {
                let mut held = budget.empty_charge();
                txn.prefix_scan_paged_charged(parts, b"p:", after, limit, &mut held)
            } else {
                txn.prefix_scan_paged(parts, b"p:", after, limit)
            }
            .unwrap();
            assert!(page.rows.iter().all(|(key, value)| key == value));
            keys.extend(page.rows.iter().map(|(key, _)| key[2]));
            if page.exhausted {
                assert!(page.rows.len() <= limit);
                return keys;
            }
            assert_eq!(page.rows.len(), limit, "a page before the last is full");
            assert_eq!(page.last_key.as_ref(), page.rows.last().map(|(key, _)| key));
            resume = page.last_key;
        }
    };
    for charged in [false, true] {
        for limit in 1..=6 {
            assert_eq!(pages(&parts, limit, charged), b"abcde", "{limit}");
        }
        assert_eq!(pages(&parts[1..], 2, charged), b"bce");
    }

    let page = txn.range_scan_paged(&parts, b"p:b", b"p:e", None, 2);
    let page = page.unwrap();
    let keys: Vec<_> = page.rows.iter().map(|(key, _)| key[2]).collect();
    assert_eq!((keys, page.exhausted), (b"bc".to_vec(), false));
    let page = txn.range_scan_paged(&parts, b"p:b", b"p:e", page.last_key.as_deref(), 2);
    let page = page.unwrap();
    let keys: Vec<_> = page.rows.iter().map(|(key, _)| key[2]).collect();
    assert_eq!(
        (keys, page.exhausted),
        (b"d".to_vec(), true),
        "e is the end"
    );
}

/// The list of a page's rows is paid for whole while its rows move to a
/// larger one, the old list beside the new. Bug prevented: only the slots
/// added were asked for, so a page moved its rows into memory the budget did
/// not have.
#[test]
fn a_page_pays_for_both_lists_while_its_rows_move() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let (engine, oracle, _d) = test_engine();
    // One past the first four places.
    for row in 0..5_u8 {
        engine.put(Partition::Schema, &[b'p', row], &[row]).unwrap();
    }
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    let mut read = |limit: usize| {
        let budget = QueryBudget::new(limit as u64);
        let mut held = budget.empty_charge();
        let parts = &[Partition::Schema];
        let page = txn.prefix_scan_paged_charged::<()>(parts, b"p", None, 8, &mut held);
        (page, held.bytes(), budget.memory_peak())
    };
    let slot = core::mem::size_of::<(Vec<u8>, Vec<u8>)>();
    // The key the read starts at stays paid for, as does the one it ends at.
    let (from, row, key) = (1, 3, 2);
    let moving = from + (4 + 8) * slot + 4 * row;
    let (page, held, peak) = read(moving);
    assert_eq!(page.unwrap().rows.len(), 5);
    let kept = from + 8 * slot + 5 * row + key;
    assert_eq!(held as usize, kept, "the list it is in");
    assert_eq!(peak as usize, moving);
    let (page, _, peak) = read(moving - 1);
    assert!(
        matches!(page, Err(StorageError::Budget(BudgetStop::Memory { .. }))),
        "{:?}",
        page.map(|page| page.rows)
    );
    let before = from + 4 * slot + 4 * row;
    assert_eq!(peak as usize, before, "refused before the move");
}

#[test]
fn prefix_scan_paged_empty_prefix_is_exhausted_with_no_last_key() {
    let (engine, oracle, _d) = test_engine();
    engine.put(Partition::Node, b"q:a", b"x").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    let page = txn
        .prefix_scan_paged(&[Partition::Node], b"p:", None, 10)
        .unwrap();
    assert!(page.rows.is_empty());
    assert!(page.exhausted);
    assert!(page.last_key.is_none());
}

#[test]
fn prefix_scan_paged_exact_limit_reports_exhausted() {
    let (engine, oracle, _d) = test_engine();
    engine.put(Partition::Node, b"p:a", b"1").unwrap();
    engine.put(Partition::Node, b"p:b", b"2").unwrap();
    let mut txn = Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(engine.snapshot()),
    );
    // Exactly `limit` matching rows: exhausted, no phantom extra page.
    let page = txn
        .prefix_scan_paged(&[Partition::Node], b"p:", None, 2)
        .unwrap();
    assert_eq!(page.rows.len(), 2);
    assert!(page.exhausted);
    assert_eq!(page.last_key, Some(b"p:b".to_vec()));
}

/// Under slowdown a commit carrying writes waits its turn at the write
/// slowdown rate: a megabyte at a megabyte a second, after the second the
/// limiter's burst covers, takes most of a second; with no rate set it
/// commits at once, as it always did.
#[test]
fn commit_waits_at_the_slowdown_rate_under_slowdown_pressure() {
    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap();
    // Let the compaction monitor's startup pass land before forcing a tier.
    std::thread::sleep(std::time::Duration::from_millis(100));
    // Asks for no sync: the table one writes wakes the monitor, whose pass
    // puts the measured tier in place of the forced one.
    let wc = WriteConcern::memory();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    engine.force_write_pressure(1); // Slowdown
    let value = vec![7u8; 1024 * 1024];

    let commit = |key: &[u8]| {
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Node, key, &value).unwrap();
        let started = std::time::Instant::now();
        txn.commit(&ctx).expect("a slowed write commits");
        started.elapsed()
    };
    let free = commit(b"slow:0");
    assert!(
        free < std::time::Duration::from_millis(500),
        "no rate set, yet the commit waited {free:?}"
    );

    engine.set_write_slowdown_rate(1024 * 1024);
    // The limiter's first second of burst, then a megabyte at a megabyte a
    // second.
    commit(b"slow:1");
    let held = commit(b"slow:2");
    assert!(
        held >= std::time::Duration::from_millis(500),
        "a megabyte past the burst at a megabyte a second took {held:?}"
    );
    assert!(engine.get(Partition::Node, b"slow:2").unwrap().is_some());
}

/// The write-admission gate at the single commit locus: when the engine's
/// cached write pressure is `Stop`, a commit CARRYING WRITES is rejected
/// with a retryable backpressure error and nothing is applied; a read-only
/// commit passes untouched (there is nothing to admit), and so does a commit
/// marked exempt.
#[test]
fn commit_rejects_writes_under_stop_pressure() {
    // The compaction monitor overwrites the cached tier whenever a flush or a
    // compaction wakes it, with the real (healthy) verdict, so the forced tier
    // below must not race with it: let its startup pass land before forcing;
    // with no flush in this test nothing wakes it again.
    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));

    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    engine.force_write_pressure(2); // Stop

    // Read-only transaction: commits fine under Stop.
    let mut ro = mvcc_txn(&engine, &oracle);
    ro.get(Partition::Node, b"r").unwrap();
    ro.commit(&ctx).expect("read-only commit passes");

    // Write transaction: rejected, and the write must not be visible.
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"bp:k", b"v").unwrap();
    let err = txn
        .commit(&ctx)
        .expect_err("write commit under Stop must be rejected");
    assert!(
        matches!(err, CommitError::Backpressure),
        "expected Backpressure, got {err:?}"
    );
    assert_eq!(engine.get(Partition::Node, b"bp:k").unwrap(), None);

    // An exempt write (one that releases or records retention) commits under
    // Stop: holding it back would keep the bytes that relieve the pressure.
    let mut exempt = mvcc_txn(&engine, &oracle);
    exempt.exempt_from_write_pressure();
    exempt.put(Partition::Registry, b"bp:exempt", b"v").unwrap();
    exempt
        .commit(&ctx)
        .expect("exempt write commits under Stop");
    assert_eq!(
        engine
            .get(Partition::Registry, b"bp:exempt")
            .unwrap()
            .as_deref(),
        Some(&b"v"[..])
    );

    // Pressure clears: the same write commits.
    engine.force_write_pressure(0);
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"bp:k", b"v").unwrap();
    txn.commit(&ctx).expect("commit after drain");
    assert_eq!(
        engine.get(Partition::Node, b"bp:k").unwrap().as_deref(),
        Some(&b"v"[..])
    );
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

/// A commit that writes nothing answers with what its view saw: the snapshot
/// it reads, not the timestamp that names its attempt, which can lie far past
/// both the view and every commit. A transaction pinned at 12 saw the commit
/// at 11; its attempt is stamped 1000 and a commit at 30 lands before it
/// commits. Its receipt is exactly 11: it covers what it read and claims
/// nothing it did not. Answering 30 would name a state the view never held;
/// answering 1000, from the clock, a point an idle group never closes, so a
/// session carrying it could not read again. A transaction without a pinned
/// snapshot reads at its attempt timestamp, and that is its view. Without
/// Raft the clock bounds every commit, and the receipt is the view's last
/// timestamp.
#[test]
fn a_commit_without_writes_answers_with_what_its_view_saw() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};

    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let put = |key: &[u8]| {
        crate::engine::scope::store_unit([Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: b"v".to_vec(),
        }])
    };
    let receipt_of = |txn: &mut Transaction<'_>| {
        txn.commit(&ctx)
            .expect("a commit without writes")
            .commit_ts
            .expect("a receipt")
            .as_raw()
    };

    let (engine, oracle, _d) = test_engine();
    engine.register_raft_fence(Arc::new(OpenFence));
    engine
        .apply_raft_proposal(&put(b"seen"), 11, 1, 0, |_| false)
        .expect("apply the commit at 11");
    let mut pinned = Transaction::new(&engine, Some(&oracle), Timestamp::from_raw(1_000), Some(12));
    let mut unpinned = Transaction::new(&engine, Some(&oracle), Timestamp::from_raw(1_000), None);
    engine
        .apply_raft_proposal(&put(b"later"), 30, 2, 0, |_| false)
        .expect("apply the commit at 30");
    assert_eq!(
        receipt_of(&mut pinned),
        11,
        "pinned at 12: exactly the commit it saw"
    );
    assert_eq!(
        engine.view_receipt(12),
        Some(11),
        "a statement reading the same snapshot gets the same receipt"
    );
    assert_eq!(
        receipt_of(&mut unpinned),
        30,
        "no pin: its attempt timestamp is its view, which holds the commit at 30"
    );

    let (engine, oracle, _d) = test_engine();
    let mut txn = mvcc_txn(&engine, &oracle);
    let view = engine.snapshot();
    let receipt = txn
        .commit(&ctx)
        .expect("a commit without writes")
        .commit_ts
        .expect("a receipt")
        .as_raw();
    assert_eq!(receipt, view - 1, "without Raft: the view's last timestamp");
}

/// A pipeline on a member that is not the leader: every proposal is refused.
struct NotLeaderPipeline;

impl coordinode_core::txn::proposal::ProposalPipeline for NotLeaderPipeline {
    fn propose_and_wait(
        &self,
        _proposal: &coordinode_core::txn::proposal::RaftProposal,
    ) -> Result<
        coordinode_core::txn::proposal::ProposalOutcome,
        coordinode_core::txn::proposal::ProposalError,
    > {
        Err(coordinode_core::txn::proposal::ProposalError::NotLeader { leader_id: Some(2) })
    }
}

/// A write concern decides when the caller is answered, never whether the
/// write is replicated. With w:0 the commit used to apply straight to the
/// local engine, bypassing the pipeline: on a member that is not the leader
/// that left a record no other member would ever see. The commit must go to
/// the pipeline like any other, so here it fails and nothing is written.
#[test]
fn a_fire_and_forget_commit_never_writes_outside_the_pipeline() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::w0();
    let pipeline = NotLeaderPipeline;
    let ids = coordinode_core::txn::proposal::ProposalIdGenerator::new();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: Some(&pipeline),
        id_gen: Some(&ids),
    };

    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Node, b"w0:node", b"v").unwrap();
    txn.merge_adj_add(b"w0:adj", 7);
    let err = txn
        .commit(&ctx)
        .expect_err("a member that is not the leader cannot commit, whatever the write concern");
    assert!(
        matches!(err, CommitError::NotLeader { .. }),
        "expected NotLeader, got {err:?}"
    );

    assert_eq!(
        engine.get(Partition::Node, b"w0:node").unwrap(),
        None,
        "a refused commit left a local record"
    );
    assert_eq!(
        engine.get(Partition::Adj, b"w0:adj").unwrap(),
        None,
        "a refused commit left a local adjacency operand"
    );
}

/// A pipeline that answers every proposal with one error.
struct FailingPipeline(coordinode_core::txn::proposal::ProposalError);

impl coordinode_core::txn::proposal::ProposalPipeline for FailingPipeline {
    fn propose_and_wait(
        &self,
        _proposal: &coordinode_core::txn::proposal::RaftProposal,
    ) -> Result<
        coordinode_core::txn::proposal::ProposalOutcome,
        coordinode_core::txn::proposal::ProposalError,
    > {
        Err(self.0.clone())
    }
}

/// A leader that stepped down while the write waited, a write not seen
/// committed and a write concern that timed out all leave a write that may
/// still commit. The commit says so with its cause, never as a failure that
/// applied nothing: the caller must not take it for a refusal and retry it
/// blindly.
#[test]
fn a_write_whose_outcome_is_unknown_is_reported_as_such() {
    use coordinode_core::txn::proposal::{ProposalError, UnknownOutcome};

    let cases = [
        (
            ProposalError::LeadershipLost { term: 5 },
            UnknownOutcome::LeadershipLost { term: 5 },
        ),
        (
            ProposalError::Timeout { retries: 3 },
            UnknownOutcome::NotSeenCommitted { retries: 3 },
        ),
        (
            ProposalError::WriteConcernTimeout { timeout_ms: 200 },
            UnknownOutcome::WriteConcernTimeout { timeout_ms: 200 },
        ),
    ];
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::majority();
    let ids = coordinode_core::txn::proposal::ProposalIdGenerator::new();
    for (failure, expected) in cases {
        let pipeline = FailingPipeline(failure);
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        };
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Node, b"unknown:node", b"v").unwrap();
        let err = txn.commit(&ctx).expect_err("the pipeline failed");
        assert!(
            matches!(err, CommitError::OutcomeUnknown(cause) if cause == expected),
            "expected an unknown outcome {expected:?}, got {err:?}"
        );
    }
}

/// A proposal the log took nothing of is told from a write conflict, with the
/// log's reason as its message: the two are tried again differently.
#[test]
fn a_commit_the_log_refused_is_told_from_a_write_conflict() {
    use coordinode_core::txn::proposal::ProposalError;

    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::majority();
    let ids = coordinode_core::txn::proposal::ProposalIdGenerator::new();
    for refusal in [
        ProposalError::LeaderNotReady { waited_ms: 1 },
        ProposalError::BelowClosedBound {
            commit_ts: 1,
            closed_below: 2,
        },
        ProposalError::CatalogBehind,
    ] {
        let reason = refusal.to_string();
        let pipeline = FailingPipeline(refusal);
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        };
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Node, b"refused:node", b"v").unwrap();
        let err = txn.commit(&ctx).expect_err("the log refused it");
        assert_eq!(err.to_string(), reason);
        assert!(matches!(err, CommitError::RefusedByLog(_)), "{err:?}");
        assert_eq!(engine.get(Partition::Node, b"refused:node").unwrap(), None);
    }
}

/// A volatile commit takes the one commit path: it is committed state the
/// moment `commit` returns, has exactly one effect, reports its commit
/// timestamp and releases its keys like any commit, under both levels.
#[test]
fn a_volatile_commit_is_committed_at_once_and_lands_once() {
    use crate::engine::local_pipeline::OwnedLocalProposalPipeline;
    use coordinode_core::txn::proposal::ProposalIdGenerator;

    let (engine, oracle, _d) = test_engine();
    let pipeline = OwnedLocalProposalPipeline::new(&engine);
    let ids = ProposalIdGenerator::new();
    for (i, wc) in [WriteConcern::memory(), WriteConcern::cache()]
        .iter()
        .enumerate()
    {
        let ctx = CommitContext {
            write_concern: wc,
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        };
        let key = format!("vol:node:{i}");
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Node, key.as_bytes(), b"v").unwrap();
        txn.push_counter_delta(b"vol:count", 1);
        let outcome = txn.commit(&ctx).unwrap();
        assert!(outcome.commit_ts.is_some(), "{wc}: {outcome:?}");

        assert_eq!(
            mvcc_txn(&engine, &oracle)
                .get(Partition::Node, key.as_bytes())
                .unwrap()
                .as_deref(),
            Some(b"v".as_slice()),
            "{wc}: a committed read sees the write once it returns"
        );
        let counter = mvcc_txn(&engine, &oracle)
            .get(Partition::Counter, b"vol:count")
            .unwrap()
            .map_or(0, |bytes| {
                crate::engine::merge::decode_counter(&bytes).unwrap()
            });
        assert_eq!(counter, i as i64 + 1, "{wc}: the operand landed once");
        assert_eq!(engine.pending_commits().in_flight(), 0, "{wc}");
    }

    // The keys are free for the next writer at once.
    let majority = WriteConcern::majority();
    let mut next = mvcc_txn(&engine, &oracle);
    next.put(Partition::Node, b"vol:node:0", b"w").unwrap();
    next.commit(&CommitContext {
        write_concern: &majority,
        pipeline: Some(&pipeline),
        id_gen: Some(&ids),
    })
    .expect("a volatile commit holds its keys no longer than any commit");
}

/// A volatile commit that writes the catalog is published like any other:
/// the one write path has no level it cannot serve.
#[test]
fn a_volatile_commit_may_change_the_schema() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::memory();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let generation = engine.schema_generation();
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.put(Partition::Schema, b"schema:label:Volatile", b"{}")
        .unwrap();
    txn.note_schema_change();
    txn.commit(&ctx).expect("a schema write under j:memory");
    assert!(
        engine.schema_generation() > generation,
        "the change was published"
    );
}

/// Unique values taken while an index is being built, several in one commit.
mod unique_while_building {
    use super::*;
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::index::derive::{IndexInterpretation, KEY_CODEC, PropertyRef, tuples};
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, UncoveredSource};

    const EMAIL: u32 = 7;

    fn email(v: &str) -> Value {
        Value::String(v.into())
    }

    /// A `User` node holding `value`; the uncovered read finds holders of the
    /// claim's label through its catalog binding.
    fn record(engine: &StorageEngine, value: &str) -> Vec<u8> {
        let user = crate::engine::test_labels::bind(engine, "User");
        let mut record = NodeRecord::new(user);
        record.set(EMAIL, email(value));
        record.to_msgpack().unwrap()
    }

    fn key(engine: &StorageEngine, id: u64) -> Vec<u8> {
        encode_node_key(engine.node_shard(), NodeId::from_raw(id))
    }

    /// A claim on `value` taken by node `id`, the build covered through
    /// stored node `covered`.
    fn claim(engine: &StorageEngine, id: u64, value: &str, covered: Option<u64>) -> Claim {
        let interpretation = IndexInterpretation {
            codec: KEY_CODEC,
            generation: GenerationId::from_raw(3),
            unique: true,
            sparse: false,
            properties: vec![PropertyRef {
                field: Some(EMAIL),
                name: "email".into(),
            }],
            filter: None,
        };
        Claim::new(
            ClaimScope::UniqueValue {
                generation: interpretation.generation,
                tuple: tuples(&[email(value)]).unwrap().pop().unwrap(),
            },
            ClaimPredicate::UniqueHolder {
                node: NodeId::from_raw(id),
                uncovered: Some(std::sync::Arc::new(UncoveredSource {
                    shard_id: engine.node_shard(),
                    label: "User".into(),
                    interpretation,
                    covered_through: covered.map(|c| key(engine, c)),
                    read_limit: 1_000,
                })),
                timeline: None,
            },
            0,
        )
    }

    fn commit_new_users(
        engine: &StorageEngine,
        oracle: &TimestampOracle,
        users: &[(u64, &str, Option<u64>)],
    ) -> Result<(), CommitError> {
        let wc = WriteConcern::default();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        let mut txn = mvcc_txn(engine, oracle);
        for (id, value, covered) in users {
            txn.put(Partition::Node, &key(engine, *id), &record(engine, value))
                .unwrap();
            txn.claim(claim(engine, *id, value, *covered));
        }
        txn.commit(&ctx).map(|_| ())
    }

    /// Several values in one commit are decided together: a stored node
    /// holding any one of them refuses the commit, naming it, and nothing of
    /// the commit is applied; free values alone commit.
    #[test]
    fn one_held_value_among_many_refuses_the_commit() {
        let (engine, oracle, _d) = test_engine();
        engine
            .put(Partition::Node, &key(&engine, 1), &record(&engine, "b@x"))
            .unwrap();

        let err = commit_new_users(
            &engine,
            &oracle,
            &[(10, "a@x", None), (11, "b@x", None), (12, "c@x", None)],
        )
        .expect_err("b@x is held");
        assert!(
            matches!(&err, CommitError::UniqueValueHeld { holder, .. } if holder.as_raw() == 1),
            "{err:?}"
        );
        assert_eq!(
            engine.get(Partition::Node, &key(&engine, 10)).unwrap(),
            None
        );

        commit_new_users(&engine, &oracle, &[(10, "a@x", None), (12, "c@x", None)])
            .expect("free values");
    }

    /// Claims of one index stating different cursors are decided from the
    /// oldest: a node the newer cursor passed may not have its entry yet as
    /// far as the older claim knows.
    #[test]
    fn claims_of_one_index_are_read_from_the_oldest_cursor() {
        let (engine, oracle, _d) = test_engine();
        for (id, value) in [(1, "a@x"), (3, "held@x"), (5, "e@x")] {
            engine
                .put(Partition::Node, &key(&engine, id), &record(&engine, value))
                .unwrap();
        }

        let err = commit_new_users(
            &engine,
            &oracle,
            &[(10, "held@x", Some(5)), (11, "free@x", None)],
        )
        .expect_err("node 3 is read from the older cursor");
        assert!(
            matches!(&err, CommitError::UniqueValueHeld { holder, .. } if holder.as_raw() == 3),
            "{err:?}"
        );
    }
}

/// A waiting commit's turn on its claims and on its keys share one allowance.
mod overlap_wait {
    use super::*;
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, ClaimSet};
    use std::time::{Duration, Instant};

    const KEY: &[u8] = b"node:guarded";

    /// An attempt that writes `KEY` and references node 1.
    fn attempt<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
        let mut txn = mvcc_txn(engine, oracle);
        let generation = txn.schema_generation();
        txn.claim(Claim::new(
            ClaimScope::Node(NodeId::from_raw(1)),
            ClaimPredicate::EndpointAlive,
            generation,
        ));
        txn.put(Partition::Node, KEY, b"v").unwrap();
        txn
    }

    /// A claim no attempt referencing node 1 coexists with.
    fn destroying(txn: &Transaction<'_>) -> ClaimSet {
        let mut set = ClaimSet::new();
        set.insert(Claim::new(
            ClaimScope::Node(NodeId::from_raw(1)),
            ClaimPredicate::EndpointDestroyed,
            txn.schema_generation(),
        ));
        set
    }

    /// The commit waits for an attempt holding a conflicting claim, then for
    /// a commit in flight on its key. The time spent on the claim counts
    /// against the one allowance: with the key still held, the commit is
    /// refused once the allowance as a whole runs out, not after a second
    /// full allowance started at the key. Before, each wait ran its own
    /// timer from the same allowance.
    #[test]
    fn the_claim_wait_and_the_key_wait_share_one_allowance() {
        let (engine, oracle, _d) = test_engine();
        let wc = WriteConcern::default();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        let allowance = Duration::from_millis(600);
        let mut txn = attempt(&engine, &oracle);
        txn.wait_for_overlapping_commits(allowance);
        let claim = engine
            .claim_registry()
            .reserve_attempt(&destroying(&txn))
            .expect("the other attempt holds its claim");
        let (_, key) = engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                vec![(engine.tree_id(Partition::Node), KEY.to_vec())],
                Vec::new(),
                None,
            )
            .expect("a commit in flight on the key");
        let started = Instant::now();
        let err = std::thread::scope(|s| {
            s.spawn(move || {
                std::thread::sleep(Duration::from_millis(400));
                drop(claim);
            });
            txn.commit(&ctx).expect_err("the key is still held")
        });
        let waited = started.elapsed();
        assert!(matches!(err, CommitError::Conflict(_)), "{err:?}");
        assert!(waited >= allowance, "it waited its allowance: {waited:?}");
        assert!(
            waited < allowance + Duration::from_millis(300),
            "the key wait started a second allowance: {waited:?}"
        );
        drop(key);
        assert_eq!(
            engine.get(Partition::Node, KEY).unwrap(),
            None,
            "nothing applied"
        );
    }

    /// A commit cancelled while it waits for a conflicting claim ends at once
    /// with its cancellation and holds nothing: neither its claims nor a
    /// reservation of its keys stay behind, and it never applies once the
    /// conflict is gone. Before, the claim wait did not look at the command's
    /// cancellation and ran its whole allowance.
    #[test]
    fn a_commit_cancelled_while_it_waits_for_a_claim_stops_and_holds_nothing() {
        let (engine, oracle, _d) = test_engine();
        let wc = WriteConcern::default();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        let cancel = coordinode_core::budget::CancelFlag::new();
        let mut txn = attempt(&engine, &oracle);
        txn.wait_for_overlapping_commits(Duration::from_secs(20));
        txn.charge_writes_to(Some(Arc::new(
            coordinode_core::budget::QueryBudget::new(u64::MAX).with_cancel(cancel.clone()),
        )));
        let claim = engine
            .claim_registry()
            .reserve_attempt(&destroying(&txn))
            .expect("the other attempt holds its claim");
        let started = Instant::now();
        let err = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                cancel.cancel();
            });
            txn.commit(&ctx).expect_err("cancelled while waiting")
        });
        assert!(
            matches!(
                err,
                CommitError::Budget(coordinode_core::budget::BudgetStop::Cancelled)
            ),
            "{err:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the cancellation ended the wait"
        );
        drop(claim);
        assert_eq!(
            engine.claim_registry().attempts(),
            0,
            "the cancelled commit holds no claim"
        );
        // A later writer of the key is admitted: no reservation stayed.
        let mut later = mvcc_txn(&engine, &oracle);
        later.put(Partition::Node, KEY, b"later").unwrap();
        later.commit(&ctx).expect("the key is free");
        assert_eq!(
            engine.get(Partition::Node, KEY).unwrap().as_deref(),
            Some(&b"later"[..]),
            "the cancelled commit never applied"
        );
    }
}

/// Two writers under one label whose schema stays the same do not depend on
/// each other, even when a schema change elsewhere lands between their
/// starts and the two read different schema generations: each one's own
/// evaluation at commit decides whether the label's schema it read still
/// stands. An activation of the label held beside a writer still keeps it
/// out. Before, the second writer was refused because the two claims named
/// different generations, though neither one's label had changed.
#[test]
fn writers_under_one_unchanged_label_coexist_across_a_schema_change_elsewhere() {
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate};

    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        crate::engine::core::Deployment::open_with_oracle(&config, oracle.clone()).unwrap();
    let a = deployment
        .engine(deployment.create_namespace("a").unwrap())
        .unwrap();
    let b = deployment
        .engine(deployment.create_namespace("b").unwrap())
        .unwrap();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let writer = |key: &[u8]| {
        let mut txn = mvcc_txn(&b, &oracle);
        txn.note_label_schema_read("Doc", 0);
        txn.put(Partition::Node, key, b"v").unwrap();
        txn
    };

    // The first writer's commit is in flight: its claim is reserved under
    // the generation it read.
    let first = writer(b"doc-1");
    let mut read = ClaimSet::new();
    read.insert(Claim::new(
        first.label_schema_scope("Doc"),
        ClaimPredicate::SchemaRead { revision: 0 },
        first.schema_generation(),
    ));
    let held = deployment
        .claim_registry()
        .reserve_attempt(&read)
        .expect("the first writer holds its claim");

    // Namespace a commits a schema change of a label of its own: every later
    // attempt reads the next generation.
    let mut change = mvcc_txn(&a, &oracle);
    change
        .put(Partition::Schema, b"schema:label:Other", b"{}")
        .unwrap();
    change.note_schema_change();
    change.commit(&ctx).expect("a schema change in namespace a");
    let mut second = writer(b"doc-2");
    assert_ne!(
        second.schema_generation(),
        first.schema_generation(),
        "the second writer read the generation after the change"
    );
    second
        .commit(&ctx)
        .expect("a writer under the same unchanged label is not held by the first");
    drop(held);
    assert_eq!(
        b.get(Partition::Node, b"doc-2").unwrap().as_deref(),
        Some(&b"v"[..])
    );

    // An activation of the label in flight still keeps writers out.
    let activator = mvcc_txn(&b, &oracle);
    let mut activation = ClaimSet::new();
    activation.insert(Claim::new(
        activator.label_schema_scope("Doc"),
        ClaimPredicate::SchemaActivated { revision: 1 },
        activator.schema_generation(),
    ));
    let held = deployment
        .claim_registry()
        .reserve_attempt(&activation)
        .expect("the activation holds its claim");
    let err = writer(b"doc-3")
        .commit(&ctx)
        .expect_err("an activation of the label keeps its writers out");
    assert!(
        matches!(err, CommitError::InvariantRefused { .. }),
        "{err:?}"
    );
    drop(held);
    assert_eq!(b.get(Partition::Node, b"doc-3").unwrap(), None);
}

/// A label's schema belongs to its namespace, so a candidate published for a
/// label in one namespace keeps out the writers of that label there and
/// nowhere else: a label of the same name in another namespace is another
/// schema. Before, the claim named the label alone, and a commit writing
/// under it in one namespace was refused while another namespace published a
/// first schema of its own label of that name.
#[test]
fn a_schema_publication_keeps_out_writers_of_its_own_namespace_only() {
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate};

    let dir = tempfile::tempdir().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        crate::engine::core::Deployment::open_with_oracle(&config, oracle.clone()).unwrap();
    let a = deployment
        .engine(deployment.create_namespace("a").unwrap())
        .unwrap();
    let b = deployment
        .engine(deployment.create_namespace("b").unwrap())
        .unwrap();
    let wc = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };

    // Namespace b publishes a candidate schema of `Doc`, its commit in
    // flight: its claim is reserved.
    let publisher = mvcc_txn(&b, &oracle);
    let mut publication = ClaimSet::new();
    publication.insert(Claim::new(
        publisher.label_schema_scope("Doc"),
        ClaimPredicate::CandidatePublished { revision: 1 },
        publisher.schema_generation(),
    ));
    let held = deployment
        .claim_registry()
        .reserve_attempt(&publication)
        .expect("the publication holds its claim");

    let writer = |engine| {
        let mut txn = mvcc_txn(engine, &oracle);
        txn.note_label_schema_read("Doc", 0);
        txn.put(Partition::Node, b"doc-1", b"v").unwrap();
        txn
    };
    writer(&a)
        .commit(&ctx)
        .expect("a publication in another namespace does not hold this label");
    let err = writer(&b)
        .commit(&ctx)
        .expect_err("the publication keeps writers of its own namespace out");
    assert!(
        matches!(err, CommitError::InvariantRefused { .. }),
        "{err:?}"
    );
    drop(held);
    assert_eq!(
        a.get(Partition::Node, b"doc-1").unwrap().as_deref(),
        Some(&b"v"[..])
    );
    assert_eq!(b.get(Partition::Node, b"doc-1").unwrap(), None);
}

/// A definition rewritten with the same bytes is another version: a page
/// bound to it as a snapshot before the rewrite read it is refused once the
/// rewrite lands, and a page bound to it as a snapshot after reads it
/// commits. Equal bytes never stand for an unchanged record; the condition
/// is the commit that wrote it.
#[test]
fn a_page_bound_before_a_same_bytes_rewrite_is_refused() {
    const DEFINITION: &[u8] = b"idx:def:by_name";
    const SIDE: &[u8] = b"node:00:00000003";
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let write = || {
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Schema, DEFINITION, b"as it stands")
            .expect("stage");
        txn.commit(&ctx()).expect("write the definition");
    };
    let page = |txn: &mut Transaction<'_>| {
        let snapshot = txn.snapshot().expect("a snapshot");
        let (_, version) = engine
            .get_conditioned_at(&snapshot, Partition::Schema, DEFINITION)
            .expect("read")
            .expect("the definition");
        txn.bind_index_condition(DEFINITION, Some(version))
            .expect("bind");
        txn.put(Partition::Node, SIDE, b"page").expect("stage");
        version
    };
    let version = || {
        engine
            .record_version(Partition::Schema, DEFINITION)
            .expect("version")
            .expect("the definition")
    };
    write();
    let written = version();
    let mut before = mvcc_txn(&engine, &oracle);
    let stale = page(&mut before);
    write();
    let rewritten = version();
    let mut after = mvcc_txn(&engine, &oracle);
    let fresh = page(&mut after);

    assert_eq!(stale, written, "the page before read the first write");
    assert_eq!(fresh, rewritten, "the page after read the rewrite");
    assert_ne!(stale, fresh, "the rewrite is another version");
    // A page binds the index it writes: a moved definition refuses it as a
    // conflict over that index.
    assert!(
        matches!(before.commit(&ctx()), Err(CommitError::Conflict(_))),
        "the stale page was not refused as a conflict"
    );
    assert_eq!(engine.get(Partition::Node, SIDE).unwrap(), None);
    after
        .commit(&ctx())
        .expect("the page bound after the rewrite");
    assert_eq!(
        engine.get(Partition::Node, SIDE).unwrap().as_deref(),
        Some(&b"page"[..])
    );
}

/// A catalog write accepted with a rebase stands on a later write of its
/// record only as the rebase decides, once the commit holds the key: a
/// declined rebase refuses the commit as the moved condition would, an
/// accepted one writes the value the rebase gave over what stands, and a
/// value the rebase cannot read fails the commit rather than passing for a
/// conflict. A condition the caller stated on the same record keeps its own
/// check.
#[test]
fn a_rebased_condition_stands_on_a_later_write_only_as_its_rebase_decides() {
    const DEFINITION: &[u8] = b"idx:def:lookup";
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ctx = || CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let write = |value: &[u8]| {
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Schema, DEFINITION, value)
            .expect("stage");
        txn.commit(&ctx()).expect("write the definition");
    };
    let version = || {
        engine
            .record_version(Partition::Schema, DEFINITION)
            .expect("version")
            .expect("the definition")
    };
    // A change staged on `read`, the version its snapshot showed, rebased by
    // `rebase` when the record moved before its commit.
    let staged = |read: u64, rebase: ConditionRebase| {
        let mut txn = mvcc_txn(&engine, &oracle);
        txn.put(Partition::Schema, DEFINITION, b"building+parts")
            .expect("stage");
        txn.accept_condition_rebasing(Partition::Schema, DEFINITION, read, rebase)
            .expect("accept");
        txn
    };
    let over_ready = || -> ConditionRebase {
        Box::new(|standing: &[u8], staged: &mut Vec<u8>| {
            let stands = standing == b"ready" && staged == b"building+parts";
            if stands {
                staged.clear();
                staged.extend_from_slice(b"ready+parts");
            }
            Ok(stands)
        })
    };

    write(b"building");
    let read = version();
    let mut declined = staged(read, over_ready());
    write(b"failed");
    assert!(
        matches!(
            declined.commit(&ctx()),
            Err(CommitError::RevisionMismatch { .. })
        ),
        "a write the rebase does not stand on refuses the commit"
    );
    assert_eq!(
        engine
            .get(Partition::Schema, DEFINITION)
            .unwrap()
            .as_deref(),
        Some(&b"failed"[..])
    );

    write(b"building");
    let read = version();
    let mut accepted = staged(read, over_ready());
    write(b"ready");
    accepted
        .commit(&ctx())
        .expect("the rebase stands on the readiness");
    assert_eq!(
        engine
            .get(Partition::Schema, DEFINITION)
            .unwrap()
            .as_deref(),
        Some(&b"ready+parts"[..])
    );

    write(b"building");
    let read = version();
    let mut held = staged(read, over_ready());
    held.expect_version(Partition::Schema, DEFINITION, Some(read))
        .expect("the caller's own condition");
    write(b"ready");
    assert!(
        matches!(
            held.commit(&ctx()),
            Err(CommitError::RevisionMismatch { .. })
        ),
        "the caller's condition on the same record is not rebased"
    );

    write(b"building");
    let read = version();
    let mut unreadable = staged(
        read,
        Box::new(|_: &[u8], _: &mut Vec<u8>| Err(StorageError::Serialization("unreadable".into()))),
    );
    write(b"ready");
    assert!(
        matches!(
            unreadable.commit(&ctx()),
            Err(CommitError::Storage(StorageError::Serialization(_)))
        ),
        "a value the rebase cannot read fails the commit"
    );
}

/// A pipeline that, while the commit it is handed is still registered in
/// flight, records where a scan of `prefix` in the node trees would take its
/// snapshot, then refuses the commit so nothing is applied.
struct ScanObservingPipeline<'e> {
    engine: &'e StorageEngine,
    prefix: &'static [u8],
    seen: parking_lot::Mutex<Option<(u64, u64)>>,
}

impl coordinode_core::txn::proposal::ProposalPipeline for ScanObservingPipeline<'_> {
    fn propose_and_wait(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
    ) -> Result<
        coordinode_core::txn::proposal::ProposalOutcome,
        coordinode_core::txn::proposal::ProposalError,
    > {
        let trees = [
            self.engine.tree_id(Partition::Node),
            self.engine.tree_id(Partition::NodeHistory),
        ];
        let scan = crate::engine::pending::NodeScan {
            trees: &trees,
            prefix: Some(self.prefix),
        };
        let floor = self.engine.pending_commits().snapshot_floor_for_scan(
            self.engine.view_scope(),
            scan,
            || u64::MAX,
        );
        *self.seen.lock() = Some((proposal.commit_ts.as_raw(), floor));
        Err(coordinode_core::txn::proposal::ProposalError::NotLeader { leader_id: Some(2) })
    }
}

/// What a commit registers while it is in flight decides whether a scan of
/// one shard's node rows may read above it. A commit whose one effect is a
/// node row outside the shard is passed; one writing a row inside the shard
/// is not; nor is the same row outside the shard written beside an effect
/// its one key does not name (a range removal). Before, every commit
/// registered only its keys, and a scan could not tell a commit that
/// changes nothing it reads from one that might.
#[test]
fn a_shard_scan_reads_above_only_a_commit_whose_one_effect_is_outside_it() {
    let (engine, oracle, _d) = test_engine();
    let wc = WriteConcern::default();
    let ids = coordinode_core::txn::proposal::ProposalIdGenerator::new();
    let observe = |stage: &dyn Fn(&mut Transaction<'_>)| {
        let pipeline = ScanObservingPipeline {
            engine: &engine,
            prefix: b"node:01:",
            seen: parking_lot::Mutex::new(None),
        };
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        };
        let mut txn = mvcc_txn(&engine, &oracle);
        stage(&mut txn);
        txn.commit(&ctx)
            .expect_err("the pipeline refuses every commit");
        pipeline
            .seen
            .into_inner()
            .expect("the commit reached the pipeline")
    };

    let (_, floor) = observe(&|txn| {
        txn.put(Partition::Node, b"node:02:00000001", b"v").unwrap();
    });
    assert_eq!(floor, u64::MAX, "the scan stayed below a row outside it");

    let (commit_ts, floor) = observe(&|txn| {
        txn.put(Partition::Node, b"node:01:00000001", b"v").unwrap();
    });
    assert_eq!(floor, commit_ts, "the scan read above a row inside it");

    let (commit_ts, floor) = observe(&|txn| {
        txn.put(Partition::Node, b"node:02:00000002", b"v").unwrap();
        txn.remove_range(Partition::Node, b"node:01:", b"node:01;")
            .unwrap();
    });
    assert_eq!(
        floor, commit_ts,
        "the scan read above a row outside it written beside a range removal"
    );
}

/// A delta whose bytes are paid for already is staged without a moment in
/// which nothing pays for them, and without paying twice; one paid from
/// another budget is paid by the transaction's own.
#[test]
fn a_paid_delta_is_staged_under_its_payment() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    let (engine, oracle, _d) = test_engine();
    let key = encode_node_key(1, NodeId::from_raw(1));
    let operand = vec![7_u8; 4096];
    let slot = (first_delta_node() + NodeDeltas::key_bytes(&key)) as u64;
    let held = operand.capacity() as u64;

    // Room for the operand once.
    let budget = Arc::new(QueryBudget::new(held + slot));
    let mut txn = mvcc_txn(&engine, &oracle);
    // The labels its node had are noted, and paid for, apart from it.
    txn.note_node_basis(&key, Some(&[])).unwrap();
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    let mut paid = budget.empty_charge();
    paid.grow(held + slot).unwrap();
    txn.push_paid_node_delta(key.clone(), operand.clone(), paid)
        .unwrap();
    assert_eq!(deltas_of(&txn), [(key.clone(), operand.clone())]);
    assert_eq!(budget.memory_used(), held + slot);
    assert_eq!(budget.memory_peak(), held + slot);

    let other = QueryBudget::new(held);
    let own = Arc::new(QueryBudget::new(held + slot));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.note_node_basis(&key, Some(&[])).unwrap();
    txn.charge_writes_to(Some(Arc::clone(&own)));
    let mut paid = other.empty_charge();
    paid.grow(held).unwrap();
    txn.push_paid_node_delta(key.clone(), operand.clone(), paid)
        .unwrap();
    assert_eq!(deltas_of(&txn), [(key, operand)]);
    assert_eq!((own.memory_used(), other.memory_used()), (held + slot, 0));
}

/// A paid delta there is no room to stage is not staged, and the refusal is
/// the commit's.
#[test]
fn a_paid_delta_without_room_beside_it_refuses_the_commit() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    let (engine, oracle, _d) = test_engine();
    let operand = vec![7_u8; 4096];
    let budget = Arc::new(QueryBudget::new(operand.capacity() as u64));
    let mut txn = mvcc_txn(&engine, &oracle);
    let key = encode_node_key(1, NodeId::from_raw(1));
    txn.note_node_basis(&key, Some(&[])).unwrap();
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    let mut paid = budget.empty_charge();
    paid.grow(operand.capacity() as u64).unwrap();
    txn.push_paid_node_delta(key, operand, paid).unwrap();
    assert!(txn.node_deltas().is_empty());
    assert_eq!(budget.memory_used(), 0, "a refused delta stays charged");
    let write_concern = WriteConcern::default();
    let refused = txn.commit(&CommitContext {
        write_concern: &write_concern,
        pipeline: None,
        id_gen: None,
    });
    assert!(
        matches!(refused, Err(CommitError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
}

/// What a replaced or withdrawn write held is room for the whole statement
/// again, whichever of its operators needs it next: a value replaced by a
/// small one, a stamped record withdrawn, a delta and an adjacency operand
/// dropped. Bug prevented: the room stayed with the transaction, for later
/// writes only, and an operator after it was refused memory nobody held.
#[test]
fn a_replaced_write_gives_its_room_to_the_statement() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    const MIB: u64 = 1 << 20;
    let (engine, oracle, _d) = test_engine();
    let budget = Arc::new(QueryBudget::new(3 * MIB / 2));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    let large = vec![1_u8; MIB as usize];
    let free = |what: &str| {
        let room = budget.reserve(MIB);
        assert!(room.is_ok(), "{what}: {} held", budget.memory_used());
    };

    txn.put(Partition::Schema, b"key", &large).unwrap();
    assert!(budget.reserve(MIB).is_err(), "the value is held");
    txn.put(Partition::Schema, b"key", &[2; 64]).unwrap();
    assert_eq!(
        budget.memory_used(),
        (first_nodes().0 + b"key".len() + 64) as u64
    );
    free("replaced");

    txn.put(Partition::Schema, b"key", &large).unwrap();
    txn.delete(Partition::Schema, b"key").unwrap();
    free("deleted");

    txn.put_stamped(Partition::NodeHistory, b"h:1:a", &large)
        .unwrap();
    assert!(budget.reserve(MIB).is_err(), "the record is held");
    txn.put_stamped(Partition::NodeHistory, b"h:1:a", &[])
        .unwrap();
    free("a stamped record replaced");
    let before = budget.memory_used();
    // The node the first record made has a place for this one.
    txn.put_stamped(Partition::NodeHistory, b"h:1:b", &large)
        .unwrap();
    assert!(txn.unstage_stamped(Partition::NodeHistory, b"h:1:b"));
    assert!(!txn.unstage_stamped(Partition::NodeHistory, b"h:1:b"));
    assert_eq!(budget.memory_used(), before, "a stamped record withdrawn");

    let node = encode_node_key(1, NodeId::from_raw(1));
    // The labels the node had are noted once, whatever is dropped after.
    txn.note_node_basis(&node, Some(&[])).unwrap();
    let before = budget.memory_used();
    for round in 0..3 {
        txn.push_node_delta(node.clone(), large.clone()).unwrap();
        txn.drop_node_deltas(&node);
        assert!(txn.node_deltas().is_empty());
        // The node they lie in is paid for once, however often it is filled.
        let node = first_delta_node() as u64;
        assert_eq!(budget.memory_used(), before + node, "round {round}");
    }
    free("a delta dropped");
    let before = budget.memory_used();
    for round in 0..3 {
        txn.merge_adj_add(b"adj:A:1", 7);
        txn.drop_adj_merges(b"adj:A:1");
        let slots = (FIRST_SLOTS * STAGED_ADJ) as u64;
        assert_eq!(budget.memory_used(), before + slots, "round {round}");
    }
    assert_eq!(txn.budget_refusal(), None);
}

/// A statement pays for what it staged itself, however often it or the
/// statement before rewrote a key: what an earlier one staged was paid from
/// its own budget, so replacing or withdrawing that gives nothing back, and
/// rewriting its own writes needs no more than one more of them. Bug
/// prevented: which statement paid was guessed from totals that counted every
/// rewriting, so after many of them the next statement got nothing back.
#[test]
fn a_statement_is_given_back_only_what_it_paid_for() {
    use coordinode_core::budget::QueryBudget;
    let (engine, oracle, _d) = test_engine();
    let value = vec![7_u8; 4096];
    let size = (1 + value.len()) as u64;
    let stamped = (stamped_key(b"s") + value.len()) as u64;
    let nodes = (first_nodes().0 + first_nodes().1) as u64;
    // The delta notes the labels its node had first, in a map of its own.
    let noted = TreeRoom::default().growth::<Vec<u8>, LabelIds>(0) as u64 + 1;
    let staged = first_delta_node() + NodeDeltas::key_bytes(&vec![b'n']) + value.len();
    let delta = staged as u64 + noted;
    // Telling the first key it writes makes the list of keys and its table,
    // the second one's fits in them.
    let table = coordinode_core::budget::table_bytes::<Vec<u8>>(1);
    // Its writes lie in the node the first statement made.
    let told = (FIRST_SLOTS * core::mem::size_of::<RewrittenKeys>() + 1) as u64 + table;

    let first = Arc::new(QueryBudget::new(8 * size));
    let mut txn = mvcc_txn(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::clone(&first)));
    for _ in 0..100 {
        txn.put(Partition::Schema, b"a", &value).unwrap();
        txn.put_stamped(Partition::NodeHistory, b"s", &value)
            .unwrap();
        txn.put_stamped(Partition::NodeHistory, b"t", &value)
            .unwrap();
    }
    txn.push_node_delta(vec![b'n'], value.clone()).unwrap();
    assert_eq!(first.memory_used(), nodes + size + 2 * stamped + delta);
    let mut txn = Transaction::resume(&engine, Some(&oracle), txn.into_state());

    // Room for the writes held at the end and one more being made.
    let second = Arc::new(QueryBudget::new(3 * size + told + 512));
    txn.charge_writes_to(Some(Arc::clone(&second)));
    for _ in 0..100 {
        txn.put(Partition::Schema, b"b", &value).unwrap();
        assert_eq!(second.memory_used(), size + told, "its own value once");
    }
    assert!(txn.unstage_stamped(Partition::NodeHistory, b"t"));
    assert_eq!(second.memory_used(), size + told, "paid for by the first");
    for _ in 0..100 {
        txn.put(Partition::Schema, b"a", &value).unwrap();
        assert_eq!(second.memory_used(), 2 * size + told + 1);
    }
    // Setting the same budget again forgets nothing it paid for.
    txn.charge_writes_to(Some(Arc::clone(&second)));
    txn.delete(Partition::Schema, b"b").unwrap();
    let held = 2 * size + told + 1 - value.len() as u64;
    assert_eq!(second.memory_used(), held);

    // Of two deltas of one node only the second is its own, and it lies in a
    // node the first statement paid for.
    txn.push_node_delta(vec![b'n'], vec![1; 8]).unwrap();
    txn.drop_node_deltas(b"n");
    assert!(txn.node_deltas().is_empty());
    assert_eq!(second.memory_used(), held);
    assert_eq!(first.memory_used(), nodes + size + 2 * stamped + delta);
    assert_eq!(txn.budget_refusal(), None);
}
