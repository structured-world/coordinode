//! The memory of a commit, counted by the allocator: what a transaction goes
//! on holding once it was refused, and what deciding its claims holds beside
//! what is paid for. A binary of its own, since it replaces the global
//! allocator.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::cardinality::{
    CardinalityBound, CardinalityDescriptor, CardinalityMeasure,
};
use coordinode_core::graph::edge::{PostingList, encode_adj_key_forward, encode_adj_key_reverse};
use coordinode_core::graph::node::NodeId;
use coordinode_core::schema::definition::EdgeTypeSchema;
use coordinode_core::txn::invariant::{
    Adjacency, Claim, ClaimPredicate, ClaimScope, CountTrend, Direction,
};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_storage::engine::claims::evaluate::{Evaluation, Verdict};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::merge::decode_counter;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};
use coordinode_storage::error::{StorageError, StorageResult};
use coordinode_test_fixtures::alloc_peak::{held_against, kept_and_left_of};

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What a refused commit may leave beside what is paid for: the refusal and
/// small tables. A fraction of what the names below come to.
const AROUND: usize = 64 << 10;

/// The source of every relationship staged.
const SOURCE: u64 = 1;
/// How many targets it gets under each type.
const TARGETS: u64 = 32;

/// A name of 8 KiB, half of it escaped in a key.
fn long_name(n: usize) -> String {
    format!("{n:04}{}", "A:".repeat(4 << 10))
}

/// Stage a relationship of `edge_type` from [`SOURCE`] to each target.
fn stage(txn: &mut Transaction<'_>, edge_type: &str, targets: u64) {
    for target in (10..).take(targets as usize) {
        txn.merge_adj_add(
            &encode_adj_key_forward(edge_type, NodeId::from_raw(SOURCE)),
            target,
        );
        txn.merge_adj_add(
            &encode_adj_key_reverse(edge_type, NodeId::from_raw(target)),
            SOURCE,
        );
    }
}

fn commit(txn: &mut Transaction<'_>) -> Result<(), CommitError> {
    txn.commit(&CommitContext {
        write_concern: &WriteConcern::majority(),
        pipeline: None,
        id_gen: None,
    })
    .map(drop)
}

/// Commit what `staged` stages, which is to be refused as `expected` tells,
/// and give the bytes the transaction holds from it afterwards and those the
/// statement's budget pays for from it.
fn left_by_refused(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    staged: impl FnOnce(&mut Transaction<'_>),
    expected: impl FnOnce(&CommitError) -> bool,
) -> (usize, u64) {
    let budget = Arc::new(QueryBudget::new(1 << 30));
    let mut txn = Transaction::begin(engine, Some(oracle), oracle.next());
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    staged(&mut txn);
    let before = budget.memory_used();
    let (paid, held, left) = kept_and_left_of(
        || {
            let mut txn = txn;
            let refused = commit(&mut txn).expect_err("a refusal");
            assert!(expected(&refused), "refused for another reason");
            txn
        },
        |txn| {
            let paid = budget.memory_used();
            drop(txn);
            paid
        },
    );
    // What the store keeps of its reads outlives the transaction.
    let kept = held.checked_sub(left).expect("a drop frees");
    (kept, paid.checked_sub(before).expect("nothing given back"))
}

/// A commit refused after the changes to its counts were worked out keeps
/// none of them, however it is refused, and leaves the store as it was: the
/// next attempt counts each relationship once.
/// Bug prevented: the changes stayed in the transaction, each under a key as
/// long as the type's name, when what paid for them had been given back.
#[test]
fn a_refused_commit_keeps_no_changes_to_the_counts() {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let oracle = TimestampOracle::new();
    let owns = long_name(0);
    let mut schema = EdgeTypeSchema::new(&owns);
    schema.resolve_identity(None).unwrap();
    let mut descriptors = Vec::new();
    for direction in [Direction::Outgoing, Direction::Incoming] {
        for measure in [
            CardinalityMeasure::EdgeInstances,
            CardinalityMeasure::DistinctNeighbours,
        ] {
            let descriptor = CardinalityDescriptor {
                edge_type: owns.clone(),
                direction,
                measure,
                bound: CardinalityBound::AtLeastOne,
                schema_generation: 1,
            };
            schema.declare_cardinality(descriptor.clone()).unwrap();
            descriptors.push(descriptor);
        }
    }
    LocalSchemaStore::new(&fx.engine)
        .save_edge_type(&schema)
        .unwrap();
    // Nothing read stays in the store's cache.
    fx.engine.set_block_cache_bytes(0);
    let forward = encode_adj_key_forward(&owns, NodeId::from_raw(SOURCE));

    let by_claim = left_by_refused(
        &fx.engine,
        &oracle,
        |txn| {
            stage(txn, &owns, TARGETS);
            txn.claim(Claim::new(
                ClaimScope::Incident {
                    node: NodeId::from_raw(SOURCE),
                    edge_type: owns.clone(),
                    direction: Direction::Outgoing,
                },
                ClaimPredicate::CardinalityBound {
                    measure: CardinalityMeasure::DistinctNeighbours,
                    bound: CardinalityBound::AtMostOne,
                    trend: CountTrend::Grows,
                },
                0,
            ));
        },
        |refused| matches!(refused, CommitError::InvariantRefused { .. }),
    );
    let by_version = left_by_refused(
        &fx.engine,
        &oracle,
        |txn| {
            stage(txn, &owns, TARGETS);
            txn.expect_condition(Partition::Node, b"absent", Some(1))
                .unwrap();
        },
        |refused| matches!(refused, CommitError::RevisionMismatch { .. }),
    );
    for (by, (kept, paid)) in [("a claim", by_claim), ("a version", by_version)] {
        assert!(
            kept as u64 <= paid + AROUND as u64,
            "refused by {by}: {kept} bytes kept, {paid} paid for"
        );
    }
    assert_eq!(fx.engine.get(Partition::Adj, &forward).unwrap(), None);
    for descriptor in &descriptors {
        let mut counts = fx
            .engine
            .prefix_scan(Partition::Counter, &descriptor.counter_prefix())
            .unwrap();
        assert!(counts.next().is_none(), "a refused commit counted");
    }

    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    stage(&mut txn, &owns, TARGETS);
    commit(&mut txn).unwrap();
    for descriptor in &descriptors {
        let (node, expected) = match descriptor.direction {
            Direction::Outgoing => (SOURCE, TARGETS),
            Direction::Incoming => (10, 1),
        };
        let key = descriptor.counter_key(NodeId::from_raw(node));
        let stored = fx.engine.get(Partition::Counter, &key).unwrap().unwrap();
        assert_eq!(decode_counter(&stored).unwrap(), expected as i64);
    }
}

/// What a commit states of the types it writes is paid for by the statement,
/// whether any of them is counted or none is.
/// Bug prevented: the claim on each type's definition, and the name it owns,
/// were held outside the statement's memory.
#[test]
fn the_types_a_refused_commit_writes_are_paid_for() {
    const TYPES: usize = 64;
    let fx = coordinode_test_fixtures::engine_for_logic();
    let oracle = TimestampOracle::new();
    fx.engine.set_block_cache_bytes(0);
    let (kept, paid) = left_by_refused(
        &fx.engine,
        &oracle,
        |txn| {
            for n in 0..TYPES {
                stage(txn, &long_name(n), 1);
            }
            txn.expect_condition(Partition::Node, b"absent", Some(1))
                .unwrap();
        },
        |refused| matches!(refused, CommitError::RevisionMismatch { .. }),
    );
    assert!(
        kept >= TYPES * (8 << 10),
        "{kept} bytes hold no name of each type"
    );
    assert!(
        kept as u64 <= paid + AROUND as u64,
        "{kept} bytes kept, {paid} paid for"
    );
}

/// Whether `claim` holds for an attempt viewing the store at `read_ts`,
/// decided in `limit` bytes and never holding more than is paid for.
fn decided(
    engine: &StorageEngine,
    claim: &Claim,
    read_ts: u64,
    limit: u64,
) -> StorageResult<Verdict> {
    let nothing_staged = BTreeMap::new();
    let budget = Arc::new(QueryBudget::new(limit));
    let read = Arc::clone(&budget);
    let (verdict, held) = held_against(Arc::new(move || read.memory_used()), || {
        Evaluation::new(engine, &[], &nothing_staged, read_ts)
            .with_budget(Some(&budget))
            .decide(claim)
    });
    if let Some((event, bytes, paid)) = held.over {
        assert!(
            bytes as u64 <= paid + AROUND as u64,
            "{bytes} bytes held of {paid} paid at event {event}: {:?}",
            held.over_live
        );
    }
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
    verdict
}

/// The type of the relationships whose neighbours are compared.
const LIKES: &str = "LIKES";
/// How many neighbours the attempt sees.
const NEIGHBOURS: u64 = 1 << 18;
/// How far apart they are: enough for each to take bytes of its own in the
/// stored list.
const APART: u64 = 1 << 20;

/// Decides each of `claims`, of an attempt that saw [`NEIGHBOURS`] of
/// [`SOURCE`], as nobody wrote since and after one more neighbour joined them,
/// where it is to answer what stands beside it.
fn neighbours_seen_are_compared_in_place(claims: &[(Claim, Verdict)]) {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let key = encode_adj_key_forward(LIKES, NodeId::from_raw(SOURCE));
    let write = |neighbours: u64| {
        let neighbours = (1..=neighbours).map(|n| n * APART).collect();
        let stored = PostingList::from_sorted(neighbours).to_bytes().unwrap();
        assert!(stored.len() >= 8 * AROUND, "a copy would not be told");
        fx.engine.put(Partition::Adj, &key, &stored).unwrap();
    };

    write(NEIGHBOURS);
    let view = fx.engine.snapshot();
    // Room for a piece of one list, and for both of them decoded.
    let (short, enough) = (AROUND as u64, 64 << 20);
    for (claim, _) in claims {
        let refused = decided(&fx.engine, claim, view, short);
        assert!(
            matches!(
                refused,
                Err(StorageError::Budget(BudgetStop::Memory { .. }))
            ),
            "{claim:?}: {refused:?}"
        );
        let verdict = decided(&fx.engine, claim, view, enough).unwrap();
        assert_eq!(verdict, Verdict::Holds, "{claim:?}");
    }

    write(NEIGHBOURS + 1);
    for (claim, expected) in claims {
        let verdict = decided(&fx.engine, claim, view, enough).unwrap();
        assert_eq!(verdict, *expected, "{claim:?}");
    }
}

/// All the neighbours an attempt saw are compared with those there are now
/// where the store holds both: nothing is held of either list before it is
/// paid for, and without the room the commit is refused, not decided. With it,
/// a set nobody wrote since holds the claim and one that grew breaks it.
/// Bug prevented: the list at the attempt's view was copied whole before the
/// first byte of it was paid for.
#[test]
fn a_set_seen_before_is_compared_without_a_copy_of_it() {
    let whole_set = Claim::new(
        ClaimScope::Incident {
            node: NodeId::from_raw(SOURCE),
            edge_type: LIKES.to_owned(),
            direction: Direction::Outgoing,
        },
        ClaimPredicate::IncidentSetComplete,
        0,
    );
    neighbours_seen_are_compared_in_place(&[(whole_set, Verdict::Broken)]);
}

/// The same for one pair out of a long list: another neighbour that joins
/// leaves the claim of the pair as it was, and the one it saw absent breaks
/// it.
#[test]
fn a_pair_seen_before_is_looked_up_without_a_copy_of_its_list() {
    let pair = |nth: u64, observed| {
        Claim::new(
            ClaimScope::Pair {
                source: NodeId::from_raw(SOURCE),
                target: NodeId::from_raw(nth * APART),
                edge_type: LIKES.to_owned(),
            },
            ClaimPredicate::PairAdjacency { observed },
            0,
        )
    };
    neighbours_seen_are_compared_in_place(&[
        (pair(NEIGHBOURS, Adjacency::Present), Verdict::Holds),
        (pair(NEIGHBOURS + 1, Adjacency::Absent), Verdict::Broken),
    ]);
}
