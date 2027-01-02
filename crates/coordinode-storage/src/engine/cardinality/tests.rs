use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::transaction::{CommitContext, CommitError};
use coordinode_core::budget::{BudgetStop, CHECK_EVERY};
use coordinode_core::graph::cardinality::{CardinalityBound, IncidentCount};
use coordinode_core::schema::definition::{
    EdgeTypeSchema, PropertyDef, PropertyType, encode_edge_type_current_revision_key,
    encode_edge_type_schema_key,
};
use coordinode_core::txn::invariant::{Claim, ClaimScope};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tempfile::TempDir;

const OWNS: &str = "OWNS";

struct Fixture {
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
    dir: TempDir,
}

fn open_at(dir: TempDir) -> Fixture {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path().to_string_lossy().as_ref(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    Fixture {
        engine,
        oracle,
        dir,
    }
}

fn fixture() -> Fixture {
    open_at(tempfile::tempdir().unwrap())
}

fn txn<'a>(f: &'a Fixture) -> Transaction<'a> {
    let snap = f.engine.snapshot();
    Transaction::new(
        &f.engine,
        Some(&f.oracle),
        Timestamp::from_raw(snap),
        Some(snap),
    )
}

fn commit(txn: &mut Transaction<'_>) -> Result<(), CommitError> {
    commit_with(txn, WriteConcern::default())
}

fn commit_with(txn: &mut Transaction<'_>, wc: WriteConcern) -> Result<(), CommitError> {
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).map(|_| ())
}

fn node(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

fn descriptor(
    direction: Direction,
    measure: CardinalityMeasure,
    bound: CardinalityBound,
) -> CardinalityDescriptor {
    CardinalityDescriptor {
        edge_type: OWNS.to_string(),
        direction,
        measure,
        bound,
        schema_generation: 1,
    }
}

/// Every direction and measure, so one history checks all four counts.
fn all_descriptors() -> Vec<CardinalityDescriptor> {
    let mut all = Vec::new();
    for direction in [Direction::Outgoing, Direction::Incoming] {
        for measure in [
            CardinalityMeasure::EdgeInstances,
            CardinalityMeasure::DistinctNeighbours,
        ] {
            all.push(descriptor(direction, measure, CardinalityBound::AtLeastOne));
        }
    }
    all
}

/// Publish `OWNS` declaring `descriptors`. A string `context` identifies its
/// instances when `discriminated` and is required then; else it is optional,
/// since the edges [`add`] stages without an identity have no properties.
fn declare(f: &Fixture, discriminated: bool, descriptors: &[CardinalityDescriptor]) {
    let context = PropertyDef::new("context", PropertyType::String);
    let mut schema = EdgeTypeSchema::new(OWNS);
    schema.add_property(if discriminated {
        context.not_null()
    } else {
        context
    });
    schema
        .resolve_identity(discriminated.then_some("context"))
        .unwrap();
    publish(f, schema, descriptors);
}

/// Publish `schema` declaring `descriptors`, with its profile as the schema
/// store writes it.
fn publish(f: &Fixture, mut schema: EdgeTypeSchema, descriptors: &[CardinalityDescriptor]) {
    for d in descriptors {
        schema.declare_cardinality(d.clone()).unwrap();
    }
    let e = &f.engine;
    e.put(
        Partition::Schema,
        &encode_edge_type_schema_key(OWNS, 1),
        &schema.to_msgpack().unwrap(),
    )
    .unwrap();
    e.put(
        Partition::Schema,
        &encode_edge_type_current_revision_key(OWNS),
        &1u64.to_be_bytes(),
    )
    .unwrap();
    let profile = schema.cardinality_profile().unwrap();
    e.put(
        Partition::Schema,
        &encode_cardinality_profile_key(OWNS),
        &profile.to_msgpack().unwrap(),
    )
    .unwrap();
}

/// Rebuild and cover every descriptor in one commit each.
fn cover(f: &Fixture, descriptors: &[CardinalityDescriptor]) {
    for d in descriptors {
        let mut t = txn(f);
        rebuild(&mut t, d).unwrap();
        commit(&mut t).unwrap();
    }
}

fn instance_key(source: u64, target: u64, disc: &[u8]) -> Vec<u8> {
    let mut key = temporal_edgeprop_pair_prefix(OWNS, node(source), node(target));
    key.extend_from_slice(disc);
    key
}

/// Stage one instance of `(source, target)`: both adjacency sides, and its
/// entry when it has an identity.
fn add(t: &mut Transaction<'_>, source: u64, target: u64, disc: Option<&[u8]>) {
    t.merge_adj_add(&encode_adj_key_forward(OWNS, node(source)), target);
    t.merge_adj_add(&encode_adj_key_reverse(OWNS, node(target)), source);
    if let Some(disc) = disc {
        t.put(
            Partition::EdgeProp,
            &instance_key(source, target, disc),
            b"facets",
        )
        .unwrap();
    }
}

/// Stage removal of one instance; the adjacency goes with the last one.
fn remove(t: &mut Transaction<'_>, source: u64, target: u64, disc: Option<&[u8]>, last: bool) {
    if let Some(disc) = disc {
        t.delete(Partition::EdgeProp, &instance_key(source, target, disc))
            .unwrap();
    }
    if last {
        t.merge_adj_remove(&encode_adj_key_forward(OWNS, node(source)), target);
        t.merge_adj_remove(&encode_adj_key_reverse(OWNS, node(target)), source);
    }
}

/// The counts the engine keeps for `d`, non-zero only.
fn kept(f: &Fixture, d: &CardinalityDescriptor) -> BTreeMap<NodeId, i64> {
    let mut out = BTreeMap::new();
    for guard in f
        .engine
        .prefix_scan(Partition::Counter, &d.counter_prefix())
        .unwrap()
    {
        let (key, value) = guard.into_inner().unwrap();
        let count = crate::engine::merge::decode_counter(&value).unwrap();
        if count != 0 {
            out.insert(d.counter_node(&key).unwrap(), count);
        }
    }
    out
}

/// An independent model: the instance identities of each ordered pair.
#[derive(Default, Clone)]
struct Model {
    pairs: BTreeMap<(u64, u64), BTreeSet<Vec<u8>>>,
}

impl Model {
    /// What `d` counts per node, by its definition over the set E: every
    /// identity for instances, every opposite endpoint for neighbours.
    fn counts(&self, d: &CardinalityDescriptor) -> BTreeMap<NodeId, i64> {
        /// One scope's identities, as (neighbour, key), and its neighbours.
        type Scope = (BTreeSet<(u64, Vec<u8>)>, BTreeSet<u64>);
        let mut per_node: BTreeMap<u64, Scope> = BTreeMap::new();
        for ((s, t), keys) in &self.pairs {
            if keys.is_empty() {
                continue;
            }
            let (scope, other) = match d.direction {
                Direction::Outgoing => (*s, *t),
                Direction::Incoming => (*t, *s),
            };
            let entry = per_node.entry(scope).or_default();
            for key in keys {
                entry.0.insert((other, key.clone()));
            }
            entry.1.insert(other);
        }
        per_node
            .into_iter()
            .map(|(n, (instances, neighbours))| {
                let count = match d.measure {
                    CardinalityMeasure::EdgeInstances => instances.len(),
                    CardinalityMeasure::DistinctNeighbours => neighbours.len(),
                };
                (node(n), count as i64)
            })
            .collect()
    }
}

/// An edge with no properties is an instance and is counted: the count does
/// not depend on a facet row existing, which a property-less edge has none
/// of.
#[test]
fn a_property_less_single_edge_is_counted() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);

    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    add(&mut t, 1, 3, None);
    commit(&mut t).unwrap();

    let out_instances = &ds[0];
    let in_neighbours = &ds[3];
    assert_eq!(kept(&f, out_instances), BTreeMap::from([(node(1), 2)]));
    assert_eq!(
        kept(&f, in_neighbours),
        BTreeMap::from([(node(2), 1), (node(3), 1)])
    );
}

/// Two discriminated instances to one neighbour are two instances and one
/// neighbour, and an instance rewritten in place is the same identity, not
/// a third.
#[test]
fn parallel_instances_count_once_per_neighbour_and_upserts_are_not_new() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);

    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"work"));
    add(&mut t, 1, 2, Some(b"college"));
    commit(&mut t).unwrap();

    // The same identity written again, as a MERGE or a replay writes it.
    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"work"));
    commit(&mut t).unwrap();

    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 2)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
}

/// A count is not read until its rebuild covered it, and the rebuild counts
/// the edges stored before the constraint existed.
#[test]
fn counts_are_evidence_only_after_the_rebuild_covers_them() {
    let f = fixture();
    // Edges written while the type declared nothing: no count kept.
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    add(&mut t, 1, 3, None);
    commit(&mut t).unwrap();

    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    let none = FxHashMap::default();
    assert_eq!(
        kept_count(
            &f.engine,
            node(1),
            OWNS,
            d.direction,
            d.measure,
            &none,
            None
        )
        .unwrap(),
        None,
        "an uncovered count is never read, however it got there"
    );

    let mut t = txn(&f);
    let rebuilt = rebuild(&mut t, &d).unwrap();
    commit(&mut t).unwrap();
    assert_eq!(
        rebuilt,
        Rebuilt {
            scopes: 1,
            corrected: 1
        }
    );
    assert_eq!(
        kept_count(
            &f.engine,
            node(1),
            OWNS,
            d.direction,
            d.measure,
            &none,
            None
        )
        .unwrap(),
        Some(Ok(2))
    );

    // A second rebuild of the same descriptor would correct it again.
    let mut t = txn(&f);
    rebuild(&mut t, &d).unwrap();
    assert!(
        commit(&mut t).is_err(),
        "the coverage marker is written once, so a second rebuild is refused"
    );
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 2)]));
}

/// A commit refused for a property its definition requires changes no count,
/// whatever else it wrote, and holds nothing back: the same edges with the
/// property are counted by the next one.
#[test]
fn a_commit_refused_for_a_missing_property_counts_nothing() {
    use coordinode_core::graph::edge::{encode_edge_props, encode_edgeprop_key};
    use coordinode_core::graph::intern::{encode_field_id, field_name_key};
    use coordinode_core::graph::types::Value;

    const W: u32 = 7;
    let f = fixture();
    f.engine
        .put(Partition::Schema, &field_name_key("w"), &encode_field_id(W))
        .unwrap();
    let mut schema = EdgeTypeSchema::new(OWNS);
    schema.add_property(PropertyDef::new("w", PropertyType::Int).not_null());
    schema.resolve_identity(None).unwrap();
    let ds = all_descriptors();
    publish(&f, schema, &ds);
    cover(&f, &ds);
    let add_with_w = |t: &mut Transaction<'_>, source, target| {
        add(t, source, target, None);
        t.put(
            Partition::EdgeProp,
            &encode_edgeprop_key(OWNS, node(source), node(target)),
            &encode_edge_props(&[(W, Value::Int(1))]).unwrap(),
        )
        .unwrap();
    };
    let counts = || ds.iter().map(|d| kept(&f, d)).collect::<Vec<_>>();

    let mut t = txn(&f);
    add_with_w(&mut t, 1, 2);
    commit(&mut t).unwrap();
    let before = counts();
    assert_eq!(before[0], BTreeMap::from([(node(1), 1)]));

    // One edge has it and one does not.
    let mut t = txn(&f);
    add_with_w(&mut t, 1, 3);
    add(&mut t, 1, 4, None);
    let refused = commit(&mut t);
    assert!(
        matches!(&refused, Err(CommitError::RelationshipViolation { edge_type, .. })
            if edge_type == OWNS),
        "{refused:?}"
    );
    assert_eq!(counts(), before);

    let mut t = txn(&f);
    add_with_w(&mut t, 1, 3);
    add_with_w(&mut t, 1, 4);
    commit(&mut t).unwrap();
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 3)]));
}

/// Commits landing between the declaration and the rebuild keep their own
/// changes, and the rebuild corrects only what the snapshot shows missing,
/// so the result is exact either way the two land.
#[test]
fn a_rebuild_composes_with_changes_counted_before_it() {
    let f = fixture();
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    commit(&mut t).unwrap();

    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::DistinctNeighbours,
        CardinalityBound::AtLeastOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    // Counted from here on, but the count started from nothing.
    let mut t = txn(&f);
    add(&mut t, 1, 3, None);
    add(&mut t, 4, 5, None);
    commit(&mut t).unwrap();
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 1), (node(4), 1)]));

    cover(&f, std::slice::from_ref(&d));
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 2), (node(4), 1)]));
}

/// Two first instances of one pair cannot both derive their change from the
/// pair being empty: the neighbour would be counted twice. The second is
/// refused while the first is decided, and counted right on retry.
#[test]
fn two_first_instances_of_one_pair_count_one_neighbour() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);

    let mut first = txn(&f);
    let mut second = txn(&f);
    add(&mut first, 1, 2, Some(b"a"));
    add(&mut second, 1, 2, Some(b"b"));

    // A commit holds its reservation only while it runs, and these run on
    // one thread, so the first's is held here explicitly: it is the claim
    // its commit states on the pair it counts.
    let mut first_claims = coordinode_core::txn::invariant::ClaimSet::new();
    first_claims.insert(coordinode_core::txn::invariant::Claim::new(
        coordinode_core::txn::invariant::ClaimScope::Pair {
            source: node(1),
            target: node(2),
            edge_type: OWNS.to_string(),
        },
        ClaimPredicate::PairCounted {
            trend: CountTrend::Grows,
        },
        first.schema_generation(),
    ));
    let held = f
        .engine
        .claim_registry()
        .reserve_attempt(&first_claims)
        .unwrap();
    let refused = commit(&mut second).expect_err("the pair is being counted");
    assert!(matches!(refused, CommitError::InvariantRefused { .. }));
    drop(held);

    commit(&mut first).unwrap();
    let mut retry = txn(&f);
    add(&mut retry, 1, 2, Some(b"b"));
    commit(&mut retry).unwrap();

    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 2)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
}

/// Two removals of the last two instances cannot each assume the other
/// keeps the pair adjacent. Whichever lands second sees one instance left
/// and its removal leaving the adjacency with nothing behind it, and is
/// refused rather than counted from a pair that disagrees with itself.
#[test]
fn removing_the_last_two_instances_apart_cannot_leave_a_dangling_pair() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"a"));
    add(&mut t, 1, 2, Some(b"b"));
    commit(&mut t).unwrap();

    let mut first = txn(&f);
    let mut second = txn(&f);
    remove(&mut first, 1, 2, Some(b"a"), false);
    remove(&mut second, 1, 2, Some(b"b"), false);
    commit(&mut first).unwrap();
    let refused = commit(&mut second).expect_err("the pair would keep adjacency alone");
    assert!(matches!(refused, CommitError::InvariantRefused { .. }));

    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 1)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
}

/// First instances into different pairs of one node are independent and
/// both counted.
#[test]
fn first_instances_into_different_pairs_both_count() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);

    let mut first = txn(&f);
    let mut second = txn(&f);
    add(&mut first, 1, 2, None);
    add(&mut second, 1, 3, None);
    commit(&mut first).unwrap();
    commit(&mut second).unwrap();

    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 2)]));
}

/// A bound over a covered count is decided from the count the commit
/// leaves: an EXACTLY ONE replacement in one commit holds, a second edge
/// breaks AT MOST ONE.
#[test]
fn bounds_are_decided_from_the_kept_count_of_the_post_state() {
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};

    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::ExactlyOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    cover(&f, std::slice::from_ref(&d));
    let bound = |bound| {
        Claim::new(
            ClaimScope::Incident {
                node: node(1),
                edge_type: OWNS.to_string(),
                direction: Direction::Outgoing,
            },
            ClaimPredicate::CardinalityBound {
                measure: CardinalityMeasure::EdgeInstances,
                bound,
                trend: CountTrend::Changes,
            },
            0,
        )
    };

    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    t.claim(bound(CardinalityBound::ExactlyOne));
    commit(&mut t).unwrap();

    // Replace the one edge with another: the post-state still has one.
    let mut t = txn(&f);
    remove(&mut t, 1, 2, None, true);
    add(&mut t, 1, 3, None);
    t.claim(bound(CardinalityBound::ExactlyOne));
    commit(&mut t).unwrap();

    let mut t = txn(&f);
    add(&mut t, 1, 4, None);
    t.claim(bound(CardinalityBound::AtMostOne));
    let err = commit(&mut t).expect_err("a second edge breaks at most one");
    assert!(matches!(err, CommitError::InvariantRefused { .. }));
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 1)]));

    // Removing the only edge breaks exactly one.
    let mut t = txn(&f);
    remove(&mut t, 1, 3, None, true);
    t.claim(bound(CardinalityBound::ExactlyOne));
    assert!(commit(&mut t).is_err());
}

/// A kept count below zero is corruption, and no bound is decided from it,
/// however the bound reads.
#[test]
fn a_count_below_zero_decides_no_bound() {
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};

    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    cover(&f, std::slice::from_ref(&d));
    f.engine
        .merge(
            Partition::Counter,
            &d.counter_key(node(1)),
            &crate::engine::merge::encode_counter_delta(-3),
        )
        .unwrap();

    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    t.claim(Claim::new(
        ClaimScope::Incident {
            node: node(1),
            edge_type: OWNS.to_string(),
            direction: Direction::Outgoing,
        },
        ClaimPredicate::CardinalityBound {
            measure: CardinalityMeasure::EdgeInstances,
            bound: CardinalityBound::AtMostOne,
            trend: CountTrend::Changes,
        },
        0,
    ));
    assert!(matches!(
        commit(&mut t),
        Err(CommitError::InvariantRefused { .. })
    ));
}

/// A direct write path applies its point writes as it goes, leaving no
/// state before them to count from, so it is refused for a counted type
/// rather than leaving the count behind.
#[test]
fn a_direct_write_to_a_counted_type_is_refused() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    let mut t = Transaction::new(&f.engine, None, Timestamp::from_raw(0), None);
    add(&mut t, 1, 2, None);
    assert!(matches!(
        commit(&mut t),
        Err(CommitError::InvariantRefused { .. })
    ));
}

/// A whole posting dropped with its node takes every pair it held, and the
/// opposite scopes lose their neighbour.
#[test]
fn a_dropped_posting_counts_every_pair_it_held() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    add(&mut t, 1, 3, None);
    commit(&mut t).unwrap();

    let mut t = txn(&f);
    t.delete(Partition::Adj, &encode_adj_key_forward(OWNS, node(1)))
        .unwrap();
    t.merge_adj_remove(&encode_adj_key_reverse(OWNS, node(2)), 1);
    t.merge_adj_remove(&encode_adj_key_reverse(OWNS, node(3)), 1);
    commit(&mut t).unwrap();

    for d in &ds {
        assert_eq!(kept(&f, d), BTreeMap::new(), "{d:?}");
    }
}

/// A whole posting written over the one held changes each pair it held or
/// now holds: the neighbour kept stays counted once, the one left goes and
/// the one added comes, on both sides, the reverse postings matching.
#[test]
fn a_posting_written_whole_counts_the_pairs_it_changes() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    add(&mut t, 1, 3, None);
    commit(&mut t).unwrap();

    // 1 keeps 2, leaves 3 and gains 4, its posting written whole.
    let mut t = txn(&f);
    t.put(
        Partition::Adj,
        &encode_adj_key_forward(OWNS, node(1)),
        &PostingList::from_sorted(vec![2, 4]).to_bytes().unwrap(),
    )
    .unwrap();
    // The reverse sides written whole too, so the pair gained reaches the
    // counts only through the postings written whole.
    t.delete(Partition::Adj, &encode_adj_key_reverse(OWNS, node(3)))
        .unwrap();
    t.put(
        Partition::Adj,
        &encode_adj_key_reverse(OWNS, node(4)),
        &PostingList::from_sorted(vec![1]).to_bytes().unwrap(),
    )
    .unwrap();
    commit(&mut t).unwrap();

    let stored = |key: Vec<u8>| {
        let (_, list) = committed_posting(&f.engine, &key, None).unwrap();
        list.into_uids()
    };
    let reverse = |target: u64| stored(encode_adj_key_reverse(OWNS, node(target)));
    assert_eq!(stored(encode_adj_key_forward(OWNS, node(1))), [2, 4]);
    assert_eq!(reverse(2), vec![1], "the kept neighbour's side");
    assert_eq!(reverse(3), Vec::<u64>::new(), "the one left");
    assert_eq!(reverse(4), vec![1], "the one added");
    for d in &ds {
        let want = match d.direction {
            Direction::Outgoing => BTreeMap::from([(node(1), 2)]),
            Direction::Incoming => BTreeMap::from([(node(2), 1), (node(4), 1)]),
        };
        assert_eq!(kept(&f, d), want, "{d:?}");
    }
}

/// Counts and their coverage are durable state: a reopened engine reads the
/// same counts and keeps counting from them.
#[test]
fn counts_survive_a_reopen() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"a"));
    add(&mut t, 3, 2, Some(b"a"));
    commit(&mut t).unwrap();
    f.engine.persist().unwrap();

    let Fixture { engine, dir, .. } = f;
    drop(engine);
    let f = open_at(dir);
    let none = FxHashMap::default();
    assert_eq!(
        kept_count(
            &f.engine,
            node(2),
            OWNS,
            Direction::Incoming,
            CardinalityMeasure::DistinctNeighbours,
            &none,
            None
        )
        .unwrap(),
        Some(Ok(2))
    );
    let mut t = txn(&f);
    remove(&mut t, 3, 2, Some(b"a"), true);
    commit(&mut t).unwrap();
    assert_eq!(kept(&f, &ds[3]), BTreeMap::from([(node(2), 1)]));
}

/// A commit answered before its log entry is synced keeps the counts it
/// derived the moment it returns, each once, like any commit.
#[test]
fn a_volatile_commit_keeps_its_counts() {
    use crate::engine::local_pipeline::OwnedLocalProposalPipeline;
    use coordinode_core::txn::proposal::ProposalIdGenerator;

    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);

    let wc = WriteConcern::memory();
    let pipeline = OwnedLocalProposalPipeline::new(&f.engine);
    let ids = ProposalIdGenerator::new();
    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"a"));
    add(&mut t, 1, 2, Some(b"b"));
    t.commit(&CommitContext {
        write_concern: &wc,
        pipeline: Some(&pipeline),
        id_gen: Some(&ids),
    })
    .unwrap();
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 2)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
    assert_eq!(kept(&f, &ds[3]), BTreeMap::from([(node(2), 1)]));
}

/// A volatile commit applied directly, with no pipeline, keeps its counts the
/// same way: no level has a path of its own.
#[test]
fn a_volatile_commit_without_a_pipeline_keeps_its_counts() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);

    let mut t = txn(&f);
    add(&mut t, 1, 2, Some(b"a"));
    commit_with(&mut t, WriteConcern::memory()).unwrap();
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 1)]));
}

/// An interactive transaction is parked between statements and resumed for
/// the next; its counts are derived from everything it staged, once, when it
/// commits.
#[test]
fn a_parked_transaction_counts_all_its_statements_at_commit() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);

    let mut first = txn(&f);
    add(&mut first, 1, 2, None);
    let parked = first.into_state();
    let mut second = Transaction::resume(&f.engine, Some(&f.oracle), parked);
    add(&mut second, 1, 3, None);
    let parked = second.into_state();
    let mut last = Transaction::resume(&f.engine, Some(&f.oracle), parked);
    commit(&mut last).unwrap();

    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 2)]));
    assert_eq!(
        kept(&f, &ds[3]),
        BTreeMap::from([(node(2), 1), (node(3), 1)])
    );
}

/// A failed commit leaves nothing a retry would count twice: the derived
/// changes are taken anew by each attempt, not added to what the attempt
/// staged.
#[test]
fn a_refused_attempt_retried_counts_once() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);

    // The attempt is conditioned on a record staying absent, which is
    // checked after the counts are derived: a refusal there comes after the
    // derivation, the case a retry could double.
    let guard = b"node:guard".to_vec();
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    t.expect_version(Partition::Node, &guard, None).unwrap();
    f.engine.put(Partition::Node, &guard, b"x").unwrap();
    assert!(matches!(
        commit(&mut t),
        Err(CommitError::RevisionMismatch { .. })
    ));
    assert_eq!(kept(&f, &ds[0]), BTreeMap::new(), "nothing landed");

    f.engine.delete(Partition::Node, &guard).unwrap();
    commit(&mut t).unwrap();
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 1)]));
}

/// A profile that does not decode is reported: skipping it would leave the
/// constraint standing with its counts unkept.
#[test]
fn an_unreadable_profile_refuses_the_commit() {
    let f = fixture();
    f.engine
        .put(
            Partition::Schema,
            &encode_cardinality_profile_key(OWNS),
            &[0xC1, 0xFF],
        )
        .unwrap();
    let mut t = txn(&f);
    add(&mut t, 1, 2, None);
    assert!(matches!(commit(&mut t), Err(CommitError::Storage(_))));
    assert_eq!(
        f.engine
            .get(Partition::Adj, &encode_adj_key_forward(OWNS, node(1)))
            .unwrap(),
        None,
        "nothing of the refused commit landed"
    );
}

/// A kept count of the wrong width is corruption, never a number to decide
/// a bound with.
#[test]
fn a_count_of_the_wrong_width_is_an_error() {
    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    cover(&f, std::slice::from_ref(&d));
    f.engine
        .put(Partition::Counter, &d.counter_key(node(1)), &[1, 2, 3])
        .unwrap();
    let none = FxHashMap::default();
    let read = kept_count(
        &f.engine,
        node(1),
        OWNS,
        d.direction,
        d.measure,
        &none,
        None,
    );
    assert!(read.is_err());
}

/// A discriminated pair adjacent with no instance behind it has no count to
/// build: the rebuild says so rather than counting it as nothing, and covers
/// nothing.
#[test]
fn a_rebuild_over_a_dangling_pair_fails_and_covers_nothing() {
    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    declare(&f, true, std::slice::from_ref(&d));
    f.engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward(OWNS, node(1)),
            &crate::engine::merge::encode_add(2),
        )
        .unwrap();
    let mut t = txn(&f);
    assert!(rebuild(&mut t, &d).is_err());
    assert_eq!(
        f.engine.get(Partition::Schema, &d.coverage_key()).unwrap(),
        None
    );
}

/// A rebuild of a descriptor the type does not declare is refused: its
/// counts would be kept for a constraint nothing maintains.
#[test]
fn a_rebuild_of_an_undeclared_constraint_is_refused() {
    let f = fixture();
    let declared = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&declared));
    let other = descriptor(
        Direction::Incoming,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    let mut t = txn(&f);
    assert!(rebuild(&mut t, &other).is_err());
}

/// The trend of a scope is read from the kind of every write that can reach
/// it, on either side of the pair, and from nothing else.
#[test]
fn a_scope_trend_follows_the_writes_that_reach_it() {
    use std::collections::BTreeMap;

    let trend = |staged: &[(Vec<u8>, AdjOp)], points: &BTreeMap<_, _>| {
        scope_trend(node(1), OWNS, Direction::Outgoing, staged, points)
    };
    let none = BTreeMap::new();
    let fwd = |n| encode_adj_key_forward(OWNS, node(n));
    let rev = |n| encode_adj_key_reverse(OWNS, node(n));

    assert_eq!(trend(&[], &none), CountTrend::Unchanged);
    assert_eq!(trend(&[(fwd(1), AdjOp::Add(2))], &none), CountTrend::Grows);
    // The reverse side reaches the scope through the member it names.
    assert_eq!(
        trend(&[(rev(2), AdjOp::Remove(1))], &none),
        CountTrend::Shrinks
    );
    assert_eq!(
        trend(
            &[(fwd(1), AdjOp::Add(2)), (fwd(1), AdjOp::Remove(3))],
            &none
        ),
        CountTrend::Changes
    );
    // Another node, another type, another side's other members: untouched.
    assert_eq!(
        trend(
            &[
                (fwd(7), AdjOp::Remove(2)),
                (encode_adj_key_forward("KNOWS", node(1)), AdjOp::Remove(2)),
                (rev(2), AdjOp::Remove(9)),
            ],
            &none
        ),
        CountTrend::Unchanged
    );
    let instance = |value: Option<Vec<u8>>| {
        BTreeMap::from([((Partition::EdgeProp, instance_key(1, 2, b"a")), value)])
    };
    assert_eq!(
        trend(&[], &instance(Some(b"x".to_vec()))),
        CountTrend::Grows
    );
    assert_eq!(trend(&[], &instance(None)), CountTrend::Shrinks);
    // A whole posting dropped can only take; written whole, either way.
    let posting = |value: Option<Vec<u8>>| BTreeMap::from([((Partition::Adj, fwd(1)), value)]);
    assert_eq!(trend(&[], &posting(None)), CountTrend::Shrinks);
    assert_eq!(trend(&[], &posting(Some(Vec::new()))), CountTrend::Changes);
}

/// Additions to one node, each deciding AT LEAST ONE over it, are admitted
/// beside each other; a removal deciding the same bound is not admitted
/// beside an addition, since it could break the adder's bound.
#[test]
fn additions_under_a_lower_bound_do_not_queue_but_a_removal_does() {
    use coordinode_core::txn::invariant::{Claim, ClaimScope, ClaimSet};

    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    add(&mut t, 1, 9, None);
    commit(&mut t).unwrap();

    let bound = |trend| {
        Claim::new(
            ClaimScope::Incident {
                node: node(1),
                edge_type: OWNS.to_string(),
                direction: Direction::Outgoing,
            },
            ClaimPredicate::CardinalityBound {
                measure: CardinalityMeasure::DistinctNeighbours,
                bound: CardinalityBound::AtLeastOne,
                trend,
            },
            0,
        )
    };
    // Another adder is deciding the bound while these commit.
    let mut adder = ClaimSet::new();
    adder.insert(bound(CountTrend::Grows));
    let held = f.engine.claim_registry().reserve_attempt(&adder).unwrap();

    let mut addition = txn(&f);
    add(&mut addition, 1, 2, None);
    addition.claim(bound(CountTrend::Changes));
    commit(&mut addition).expect("an addition cannot break a lower bound");

    let mut removal = txn(&f);
    remove(&mut removal, 1, 9, None, true);
    removal.claim(bound(CountTrend::Changes));
    let refused = commit(&mut removal).expect_err("a removal could break the adder's bound");
    assert!(matches!(refused, CommitError::InvariantRefused { .. }));
    drop(held);

    commit(&mut removal).expect("alone, the removal leaves one neighbour");
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
}

/// First instances into different pairs of one node do not share a pair to
/// queue on, but they share the node's AT MOST ONE: while one is deciding
/// it the other is refused, and once the first landed the retry sees the
/// bound already met.
#[test]
fn first_instances_into_different_pairs_share_an_upper_bound() {
    use coordinode_core::txn::invariant::{Claim, ClaimScope, ClaimSet};

    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::DistinctNeighbours,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    cover(&f, std::slice::from_ref(&d));
    let bound = || {
        Claim::new(
            ClaimScope::Incident {
                node: node(1),
                edge_type: OWNS.to_string(),
                direction: Direction::Outgoing,
            },
            ClaimPredicate::CardinalityBound {
                measure: CardinalityMeasure::DistinctNeighbours,
                bound: CardinalityBound::AtMostOne,
                trend: CountTrend::Grows,
            },
            0,
        )
    };

    let mut first = txn(&f);
    let mut second = txn(&f);
    add(&mut first, 1, 2, None);
    first.claim(bound());
    add(&mut second, 1, 3, None);
    second.claim(bound());

    // The first is deciding the bound while the second commits.
    let mut held = ClaimSet::new();
    held.insert(bound());
    let reservation = f.engine.claim_registry().reserve_attempt(&held).unwrap();
    let refused = commit(&mut second).expect_err("both could pass alone and break it together");
    assert!(matches!(refused, CommitError::InvariantRefused { .. }));
    drop(reservation);

    commit(&mut first).unwrap();
    let refused = commit(&mut second).expect_err("the node already has its one neighbour");
    assert!(matches!(refused, CommitError::InvariantRefused { .. }));
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 1)]));
}

/// Run `writers` commits at once, each staged by `stage(i)` and claiming
/// `claim(i)` when given, retrying a refusal until it either lands or is
/// refused for its bound (`InvariantRefused` with no other commit in
/// flight would refuse it again). Returns how many landed.
fn race(
    f: &Fixture,
    writers: u64,
    stage: impl Fn(&mut Transaction<'_>, u64) + Sync,
    claim: impl Fn(u64) -> Option<Claim> + Sync,
) -> u64 {
    let barrier = std::sync::Barrier::new(writers as usize);
    let landed = std::sync::atomic::AtomicU64::new(0);
    let unexpected = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for i in 0..writers {
            let (barrier, landed, unexpected, stage, claim) =
                (&barrier, &landed, &unexpected, &stage, &claim);
            s.spawn(move || {
                barrier.wait();
                // Bounded: a refusal under contention is retried, one the
                // committed state alone causes ends the writer.
                for _ in 0..200 {
                    let mut t = txn(f);
                    stage(&mut t, i);
                    if let Some(c) = claim(i) {
                        t.claim(c);
                    }
                    match commit(&mut t) {
                        Ok(()) => {
                            landed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        Err(CommitError::InvariantRefused { .. } | CommitError::Conflict(_)) => {
                            std::thread::yield_now();
                        }
                        Err(other) => {
                            unexpected.lock().unwrap().push(format!("{other:?}"));
                            return;
                        }
                    }
                }
            });
        }
    });
    let unexpected = unexpected.into_inner().unwrap();
    assert!(unexpected.is_empty(), "unexpected refusals: {unexpected:?}");
    landed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Writers on threads of their own, each adding a first edge from one node
/// to a different neighbour under its AT MOST ONE, through the whole commit
/// pipeline at once: exactly one lands, and the kept count agrees with the
/// stored adjacency.
#[test]
fn concurrent_first_edges_under_one_upper_bound_land_once() {
    let f = fixture();
    let d = descriptor(
        Direction::Outgoing,
        CardinalityMeasure::DistinctNeighbours,
        CardinalityBound::AtMostOne,
    );
    declare(&f, false, std::slice::from_ref(&d));
    cover(&f, std::slice::from_ref(&d));
    let landed = race(
        &f,
        8,
        |t, i| add(t, 1, 10 + i, None),
        |_| {
            Some(Claim::new(
                ClaimScope::Incident {
                    node: node(1),
                    edge_type: OWNS.to_string(),
                    direction: Direction::Outgoing,
                },
                ClaimPredicate::CardinalityBound {
                    measure: CardinalityMeasure::DistinctNeighbours,
                    bound: CardinalityBound::AtMostOne,
                    trend: CountTrend::Grows,
                },
                0,
            ))
        },
    );
    assert_eq!(landed, 1);
    assert_eq!(kept(&f, &d), BTreeMap::from([(node(1), 1)]));
    let none = BTreeMap::new();
    let stored = enumerated_count(&f.engine, node(1), OWNS, d.direction, &[], &none, None)
        .unwrap()
        .unwrap();
    assert_eq!(stored.of(d.measure), 1);
}

/// Writers on threads of their own, each adding a first instance of the same
/// discriminated pair, all landing: the pair is one neighbour and as many
/// instances as writers, whatever order the commits took.
#[test]
fn concurrent_first_instances_of_one_pair_count_one_neighbour() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);
    let landed = race(&f, 8, |t, i| add(t, 1, 2, Some(&[b'k', i as u8])), |_| None);
    assert_eq!(landed, 8);
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 8)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
    assert_eq!(kept(&f, &ds[3]), BTreeMap::from([(node(2), 1)]));
}

/// Writers on threads of their own, each removing one instance of a pair
/// and taking the adjacency only if it believes its instance is the last:
/// none believes so, so at most all but the last land, and the counts never
/// leave a pair adjacent with no instance or count one that is gone.
#[test]
fn concurrent_removals_of_the_last_instances_keep_the_pair_consistent() {
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, true, &ds);
    cover(&f, &ds);
    let mut t = txn(&f);
    for i in 0..4u8 {
        add(&mut t, 1, 2, Some(&[b'k', i]));
    }
    commit(&mut t).unwrap();

    let landed = race(
        &f,
        4,
        |t, i| remove(t, 1, 2, Some(&[b'k', i as u8]), false),
        |_| None,
    );
    // The last one would leave the pair adjacent with nothing behind it.
    assert_eq!(landed, 3);
    assert_eq!(kept(&f, &ds[0]), BTreeMap::from([(node(1), 1)]));
    assert_eq!(kept(&f, &ds[1]), BTreeMap::from([(node(1), 1)]));
}

/// One step of a random history.
#[derive(Debug, Clone)]
enum Step {
    Add(u64, u64, u8),
    Remove(u64, u64, u8),
    Redirect(u64, u64, u64, u8),
}

fn step() -> impl proptest::strategy::Strategy<Value = Step> {
    use proptest::prelude::*;
    let n = 1u64..5;
    prop_oneof![
        (n.clone(), n.clone(), 0u8..3).prop_map(|(s, t, d)| Step::Add(s, t, d)),
        (n.clone(), n.clone(), 0u8..3).prop_map(|(s, t, d)| Step::Remove(s, t, d)),
        (n.clone(), n.clone(), n, 0u8..3).prop_map(|(s, t, u, d)| Step::Redirect(s, t, u, d)),
    ]
}

/// Stage `step` against the model's current pairs, applying it to the model
/// the way the commit should leave the graph.
fn stage(t: &mut Transaction<'_>, model: &mut Model, step: &Step, discriminated: bool) {
    let disc = |d: u8| {
        if discriminated {
            vec![b'k', d]
        } else {
            Vec::new()
        }
    };
    fn identity(discriminated: bool, key: &[u8]) -> Option<&[u8]> {
        discriminated.then_some(key)
    }
    let id = |key| identity(discriminated, key);
    match step {
        Step::Add(s, tg, d) => {
            let key = disc(*d);
            add(t, *s, *tg, id(&key));
            model.pairs.entry((*s, *tg)).or_default().insert(key);
        }
        Step::Remove(s, tg, d) => {
            let key = disc(*d);
            let Some(keys) = model.pairs.get_mut(&(*s, *tg)) else {
                return;
            };
            if !keys.remove(&key) {
                return;
            }
            remove(t, *s, *tg, id(&key), keys.is_empty());
        }
        Step::Redirect(s, from, to, d) => {
            if from == to {
                return;
            }
            let key = disc(*d);
            let present = model
                .pairs
                .get(&(*s, *from))
                .is_some_and(|keys| keys.contains(&key));
            let taken = model
                .pairs
                .get(&(*s, *to))
                .is_some_and(|keys| keys.contains(&key));
            if !present || taken {
                return;
            }
            let keys = model.pairs.get_mut(&(*s, *from)).unwrap();
            keys.remove(&key);
            remove(t, *s, *from, id(&key), keys.is_empty());
            add(t, *s, *to, id(&key));
            model.pairs.entry((*s, *to)).or_default().insert(key);
        }
    }
}

/// The same step over nodes moved up by `base`, so every history of one
/// property runs on its own nodes of one engine.
fn shift(step: &Step, base: u64) -> Step {
    match *step {
        Step::Add(s, t, d) => Step::Add(s + base, t + base, d),
        Step::Remove(s, t, d) => Step::Remove(s + base, t + base, d),
        Step::Redirect(s, t, u, d) => Step::Redirect(s + base, t + base, u + base, d),
    }
}

/// Run every generated history against one engine, checking after each
/// commit that the kept counts are the set model's, and at the end that an
/// enumeration of the stored edges agrees with both.
fn differential(discriminated: bool) {
    use proptest::test_runner::{Config, TestRunner};

    let f = fixture();
    let ds = all_descriptors();
    declare(&f, discriminated, &ds);
    cover(&f, &ds);
    let histories = proptest::collection::vec(proptest::collection::vec(step(), 1..5), 1..12);
    let next_base = std::sync::atomic::AtomicU64::new(0);
    let mut runner = TestRunner::new(Config::with_cases(48));
    runner
        .run(&histories, |steps| {
            // Steps name nodes 1..5; each history gets the next ten.
            let base = next_base.fetch_add(10, std::sync::atomic::Ordering::Relaxed) + 10;
            let mine = |n: &NodeId| n.as_raw() > base && n.as_raw() <= base + 5;
            let mut model = Model::default();
            for batch in &steps {
                let mut t = txn(&f);
                let mut next = model.clone();
                for step in batch {
                    stage(&mut t, &mut next, &shift(step, base), discriminated);
                }
                commit(&mut t).unwrap();
                model = next;
                for d in &ds {
                    let mut ours = kept(&f, d);
                    ours.retain(|n, _| mine(n));
                    proptest::prop_assert_eq!(&ours, &model.counts(d), "{:?} after {:?}", d, batch);
                }
            }
            let none = BTreeMap::new();
            for d in &ds {
                for (n, count) in model.counts(d) {
                    let counted: IncidentCount =
                        enumerated_count(&f.engine, n, OWNS, d.direction, &[], &none, None)
                            .unwrap()
                            .unwrap();
                    proptest::prop_assert_eq!(counted.of(d.measure) as i64, count);
                }
            }
            Ok(())
        })
        .unwrap();
}

/// Every count of a discriminated type follows an independent set model
/// through random histories of adds, removes, replays and redirects, several
/// to a commit.
#[test]
fn discriminated_counts_follow_the_set_model() {
    differential(true);
}

/// The same for a single-edge type, whose pair is its one instance.
#[test]
fn single_edge_counts_follow_the_set_model() {
    differential(false);
}

/// Store the posting of the targets of `source` as `targets`, by itself.
fn store_targets(f: &Fixture, source: u64, targets: std::ops::Range<u64>) {
    let list = PostingList::from_sorted(targets.collect());
    f.engine
        .put(
            Partition::Adj,
            &encode_adj_key_forward(OWNS, node(source)),
            &list.to_bytes().unwrap(),
        )
        .unwrap();
}

/// A commit that drops a large posting of a counted type keeps its members
/// and the pairs they make within what the statement may hold: with less it
/// is refused as the budget's stop, a cancelled one as that, and nothing it
/// wrote stands either way. With enough it lands.
#[test]
fn a_commit_dropping_a_large_posting_is_held_to_the_budget() {
    const TARGETS: u64 = 5_000;
    let f = fixture();
    let ds = all_descriptors();
    declare(&f, false, &ds);
    store_targets(&f, 1, 10..10 + TARGETS);
    let key = encode_adj_key_forward(OWNS, node(1));

    let drop_under = |budget: QueryBudget| {
        let mut t = txn(&f);
        t.charge_writes_to(Some(Arc::new(budget)));
        t.delete(Partition::Adj, &key).unwrap();
        commit(&mut t)
    };
    // Less than the ids of the members take, and far more than the one write.
    let refused = drop_under(QueryBudget::new(TARGETS * 8 / 2));
    assert!(
        matches!(refused, Err(CommitError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(f.engine.get(Partition::Adj, &key).unwrap().is_some());

    let cancelled = Arc::new(QueryBudget::new(u64::MAX));
    let mut t = txn(&f);
    t.charge_writes_to(Some(Arc::clone(&cancelled)));
    t.delete(Partition::Adj, &key).unwrap();
    cancelled.cancel();
    let stopped = commit(&mut t);
    assert!(
        matches!(stopped, Err(CommitError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    drop(t);
    assert!(f.engine.get(Partition::Adj, &key).unwrap().is_some());

    drop_under(QueryBudget::new(64 << 20)).unwrap();
    assert!(f.engine.get(Partition::Adj, &key).unwrap().is_none());
}

/// What a plan holds of a large posting is paid for while it holds it and
/// given back with it, and a cancelled plan ends within a batch of members
/// rather than at the end of the posting.
#[test]
fn a_plan_pays_for_the_pairs_it_holds() {
    const TARGETS: u64 = 5_000;
    let f = fixture();
    declare(&f, false, &all_descriptors());
    store_targets(&f, 1, 10..10 + TARGETS);
    let dropped = BTreeMap::from([(
        (Partition::Adj, encode_adj_key_forward(OWNS, node(1))),
        None,
    )]);
    let types = touched_types(&[], &dropped, None).unwrap();

    let budget = QueryBudget::new(u64::MAX);
    let counts = plan(&f.engine, &types, &[], &dropped, Some(&budget)).unwrap();
    assert_eq!(counts.pairs.len() as u64, TARGETS);
    let places = (size_of::<CountedPair>() + size_of::<PairWrites>()) as u64;
    assert!(budget.memory_used() >= TARGETS * (8 + places));
    assert!(budget.work_done() >= TARGETS);
    let (claims, names) = counts.claims_room();
    assert_eq!(claims, counts.claims(1).count());
    assert!(names >= claims * OWNS.len());
    drop(counts);
    assert_eq!(budget.memory_used(), 0);

    let cancelled = QueryBudget::new(u64::MAX);
    cancelled.cancel();
    let stopped = plan(&f.engine, &types, &[], &dropped, Some(&cancelled));
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert!(cancelled.work_done() <= 2 * CHECK_EVERY);
    assert_eq!(cancelled.memory_used(), 0);
}

/// The types of a commit are each found once, in the order first touched,
/// however many there are, and looking for them counts every write: it ends
/// with its statement and keeps only the list.
/// Bug prevented: each write was compared with every type found so far, and
/// nothing stopped that.
#[test]
fn many_types_are_each_found_once_within_the_budget() {
    const WRITES: u64 = 4 * CHECK_EVERY;
    let none = BTreeMap::new();
    for types in [1, FEW_TYPES as u64, FEW_TYPES as u64 + 1, WRITES / 2] {
        let name = |at: u64| format!("T{:05}", at % types);
        let staged: Vec<_> = (0..WRITES)
            .map(|at| (encode_adj_key_forward(&name(at), node(at)), AdjOp::Add(1)))
            .collect();
        let budget = QueryBudget::new(u64::MAX);
        let touched = touched_types(&staged, &none, Some(&budget)).unwrap();
        let found: Vec<&str> = touched.list.iter().map(AsRef::as_ref).collect();
        assert_eq!(found, (0..types).map(name).collect::<Vec<_>>());
        assert_eq!(budget.work_done(), WRITES, "{types} types");
        // Of the list's places, and a key to look one of them up by.
        let places = touched.list.capacity() * size_of::<TouchedType<'_>>();
        let kept = budget.memory_used() - places as u64;
        assert!(kept <= 1 << 10, "{types} types: {kept} beside the list");
        drop(touched);
        assert_eq!(budget.memory_used(), 0);

        let cancelled = QueryBudget::new(u64::MAX);
        cancelled.cancel();
        let stopped = touched_types(&staged, &none, Some(&cancelled));
        assert!(
            matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
            "{stopped:?}"
        );
        assert!(cancelled.work_done() <= 2 * CHECK_EVERY);
        assert_eq!(cancelled.memory_used(), 0);
    }
}

/// The types of a commit are found among its writes of relationships alone,
/// whatever else it writes on either side of them: operands first, then the
/// postings, then the records, in key order, each looked at counting once.
#[test]
fn types_are_found_among_the_writes_of_relationships() {
    const OTHERS: u64 = 3 * CHECK_EVERY;
    let mut points: BTreeMap<_, _> = (0..OTHERS)
        .flat_map(|n| {
            let key = n.to_be_bytes().to_vec();
            [Partition::Node, Partition::Schema].map(|part| ((part, key.clone()), None))
        })
        .collect();
    let looked = QueryBudget::new(u64::MAX);
    let touched = touched_types(&[], &points, Some(&looked)).unwrap();
    assert!(touched.list.is_empty());
    assert_eq!(looked.work_done(), 0);

    points.insert((Partition::Adj, encode_adj_key_forward("B", node(1))), None);
    points.insert((Partition::Adj, encode_adj_key_forward("C", node(1))), None);
    points.insert(
        (
            Partition::EdgeProp,
            temporal_edgeprop_pair_prefix("A", node(1), node(2)),
        ),
        None,
    );
    let staged = [(encode_adj_key_forward("D", node(1)), AdjOp::Add(1))];
    let touched = touched_types(&staged, &points, Some(&looked)).unwrap();
    let found: Vec<&str> = touched.list.iter().map(AsRef::as_ref).collect();
    assert_eq!(found, ["D", "B", "C", "A"]);
    assert_eq!(looked.work_done(), 4);
}

/// The changes to the counts are paid for with the whole of their keys,
/// whatever of the type's name is escaped in them, before each is made: with
/// room for the plan alone they are refused, and all of it is given back.
#[test]
fn the_changes_to_the_counts_are_paid_for_before_they_are_made() {
    const TARGETS: u64 = 16;
    let f = fixture();
    let name = "A:".repeat(2_000);
    let mut schema = EdgeTypeSchema::new(&name);
    schema.resolve_identity(None).unwrap();
    for d in all_descriptors() {
        schema
            .declare_cardinality(CardinalityDescriptor {
                edge_type: name.clone(),
                ..d
            })
            .unwrap();
    }
    f.engine
        .put(
            Partition::Schema,
            &encode_cardinality_profile_key(&name),
            &schema.cardinality_profile().unwrap().to_msgpack().unwrap(),
        )
        .unwrap();
    let staged: Vec<_> = (10..10 + TARGETS)
        .flat_map(|target| {
            [
                (encode_adj_key_forward(&name, node(1)), AdjOp::Add(target)),
                (encode_adj_key_reverse(&name, node(target)), AdjOp::Add(1)),
            ]
        })
        .collect();
    let none = BTreeMap::new();

    let budget = QueryBudget::new(u64::MAX);
    let types = touched_types(&staged, &none, Some(&budget)).unwrap();
    assert_eq!(types.list.len(), 1);
    // The list, the name of its own and a key to look it up by.
    let listed = budget.memory_used();
    assert!(listed >= (name.len() + edge_type_key_len(&name)) as u64);
    let mut counts = plan(&f.engine, &types, &staged, &none, Some(&budget)).unwrap();
    drop(types);
    let planned = budget.memory_used();
    // The name beside the type, and in each constraint of its profile.
    assert!(planned >= 5 * name.len() as u64);
    counts
        .derive_changes(&f.engine, &none, Some(&budget))
        .unwrap()
        .unwrap();
    // Two of the one source, two of each target.
    let changes = counts.changes();
    assert_eq!(changes.len() as u64, 2 + 2 * TARGETS);
    let keys: usize = changes.keys().map(Vec::capacity).sum();
    assert!(budget.memory_used() >= planned + keys as u64);
    drop(counts);
    assert_eq!(budget.memory_used(), 0);

    // Room for the plan and for half of the keys.
    let short = QueryBudget::new(planned + listed + keys as u64 / 2);
    let types = touched_types(&staged, &none, Some(&short)).unwrap();
    let mut counts = plan(&f.engine, &types, &staged, &none, Some(&short)).unwrap();
    drop(types);
    let refused = counts.derive_changes(&f.engine, &none, Some(&short));
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    drop(counts);
    assert_eq!(short.memory_used(), 0);
}

/// A commit that writes no counted type is not walked for a count: the plan
/// is empty and does no work for the writes.
#[test]
fn a_write_of_an_uncounted_type_costs_the_plan_nothing() {
    let f = fixture();
    let staged: Vec<_> = (0..3 * CHECK_EVERY)
        .map(|target| (encode_adj_key_forward("KNOWS", node(1)), AdjOp::Add(target)))
        .collect();
    let none = BTreeMap::new();
    let budget = QueryBudget::new(u64::MAX);
    let types = touched_types(&staged, &none, None).unwrap();
    let counts = plan(&f.engine, &types, &staged, &none, Some(&budget)).unwrap();
    assert!(counts.is_empty());
    assert_eq!(budget.work_done(), 0);
    assert_eq!(budget.memory_peak(), 0);
}

/// The stored instances of a pair and the staged writes of it are counted
/// beside each other as a set of identities would be: an instance written
/// again is one, a removed one is gone, a new one comes wherever its key
/// falls, and removing one that is not there changes nothing. Neither list is
/// held for it, and a cancelled count ends within a batch.
#[test]
fn the_instances_of_a_pair_are_counted_as_they_are_walked() {
    const STORED: u64 = 6_000;
    let f = fixture();
    declare(&f, true, &all_descriptors());
    let key = |n: u64| instance_key(1, 2, &n.to_be_bytes());
    // The stored instances stand at the even places from ten on.
    let mut held = BTreeSet::new();
    for n in (10..10 + STORED).step_by(2) {
        f.engine
            .put(Partition::EdgeProp, &key(n), b"facets")
            .unwrap();
        held.insert(n);
    }
    // Before the first one, between them, over them and past the last.
    let mut staged = BTreeMap::new();
    let mut left = held.clone();
    for n in (0..20 + STORED).step_by(3) {
        let written = n % 4 != 0;
        staged.insert(
            (Partition::EdgeProp, key(n)),
            written.then(|| b"facets".to_vec()),
        );
        if written {
            left.insert(n);
        } else {
            left.remove(&n);
        }
    }
    // Another pair's instance is none of this one's.
    staged.insert(
        (Partition::EdgeProp, instance_key(1, 3, b"k")),
        Some(b"facets".to_vec()),
    );
    let prefix = temporal_edgeprop_pair_prefix(OWNS, node(1), node(2));

    let budget = QueryBudget::new(u64::MAX);
    let mut visited = Some(BatchedWork::new(&budget));
    let counted = pair_entries(&f.engine, &prefix, &staged, &mut visited).unwrap();
    hand_over(visited).unwrap();
    assert_eq!(
        counted,
        PairChange {
            before: held.len() as u64,
            after: left.len() as u64
        }
    );
    assert!(budget.work_done() >= held.len() as u64);
    assert_eq!(budget.memory_peak(), 0);

    let cancelled = QueryBudget::new(u64::MAX);
    cancelled.cancel();
    let mut visited = Some(BatchedWork::new(&cancelled));
    let stopped = pair_entries(&f.engine, &prefix, &staged, &mut visited);
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
}

/// A scope counted by reading its edges is read within the budget: the count
/// is the same with one and without, too little room refuses it, and what it
/// read is given back.
#[test]
fn an_enumerated_scope_is_held_to_the_budget() {
    const TARGETS: u64 = 5_000;
    let f = fixture();
    declare(&f, false, &all_descriptors());
    store_targets(&f, 1, 10..10 + TARGETS);
    // One more staged, one stored staged away.
    let forward = encode_adj_key_forward(OWNS, node(1));
    let staged = [
        (forward.clone(), AdjOp::Add(5)),
        (forward, AdjOp::Remove(10)),
    ];
    let none = BTreeMap::new();
    let count = |budget: Option<&QueryBudget>| {
        let direction = Direction::Outgoing;
        enumerated_count(&f.engine, node(1), OWNS, direction, &staged, &none, budget)
    };
    let whole = Some(IncidentCount {
        instances: TARGETS,
        neighbours: TARGETS,
    });
    assert_eq!(count(None).unwrap(), whole);
    let enough = QueryBudget::new(1 << 20);
    assert_eq!(count(Some(&enough)).unwrap(), whole);
    assert!(enough.memory_peak() >= TARGETS * 8);
    assert_eq!(enough.memory_used(), 0);
    let short = QueryBudget::new(TARGETS * 8 / 2);
    let refused = count(Some(&short));
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(short.memory_used(), 0);
}
