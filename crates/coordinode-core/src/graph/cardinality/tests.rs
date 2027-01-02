use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use super::*;

fn n(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

fn at(neighbour: u64, key: &[u8]) -> IncidentInstance {
    IncidentInstance {
        neighbour: n(neighbour),
        key: key.to_vec(),
    }
}

/// Two identities to one neighbour are two instances and one neighbour; a
/// repeated identity counts once; an ordinary property-less edge (empty key)
/// is an instance like any other.
#[test]
fn the_two_measures_count_the_same_set_differently() {
    let count = IncidentCount::of_set([
        at(2, b"work"),
        at(2, b"college"),
        at(2, b"work"),
        at(3, b""),
    ]);
    assert_eq!(
        count,
        IncidentCount {
            instances: 3,
            neighbours: 2
        }
    );
    assert_eq!(count.of(CardinalityMeasure::EdgeInstances), 3);
    assert_eq!(count.of(CardinalityMeasure::DistinctNeighbours), 2);
    assert_eq!(IncidentCount::of_set([]), IncidentCount::default());
}

/// First, non-last and last transitions: only the first identity makes the
/// pair adjacent and only the last one's removal ends it; a repeated write
/// and the removal of an absent identity change nothing.
#[test]
fn a_pair_joins_on_its_first_identity_and_leaves_on_its_last() {
    // Each identity as the effect finds it and leaves it, and the change of
    // the instances and of the neighbours it makes.
    for (identities, instances, neighbours) in [
        (&[(false, true)][..], 1, 1),
        (&[(true, true), (false, true)], 1, 0),
        // Written again, and removed where there was none.
        (&[(true, true)], 0, 0),
        (&[(true, true), (false, false)], 0, 0),
        (&[(false, false)], 0, 0),
        (&[(true, false), (true, true)], -1, 0),
        (&[(true, false)], -1, -1),
        // One goes and another comes: the pair stays adjacent throughout.
        (&[(true, false), (false, true)], 0, 0),
        (&[(true, false), (true, false), (true, false)], -3, -1),
        (&[], 0, 0),
    ] {
        let mut change = PairChange::default();
        for &(before, after) in identities {
            change.note(before, after);
        }
        let deltas = [
            change.delta(CardinalityMeasure::EdgeInstances),
            change.delta(CardinalityMeasure::DistinctNeighbours),
        ];
        assert_eq!(deltas, [instances, neighbours], "{identities:?}");
    }
}

/// A descriptor names the neighbour of a pair only on its own side of the
/// constrained node; a self-loop is counted once on each side.
#[test]
fn a_descriptor_reads_the_neighbour_on_its_side() {
    let descriptor = |direction| CardinalityDescriptor {
        edge_type: "KNOWS".into(),
        direction,
        measure: CardinalityMeasure::DistinctNeighbours,
        bound: CardinalityBound::AtMostOne,
        schema_generation: 1,
    };
    let out = descriptor(Direction::Outgoing);
    let inc = descriptor(Direction::Incoming);
    assert_eq!(out.neighbour_in_scope(n(1), n(1), n(2)), Some(n(2)));
    assert_eq!(out.neighbour_in_scope(n(2), n(1), n(2)), None);
    assert_eq!(inc.neighbour_in_scope(n(2), n(1), n(2)), Some(n(1)));
    assert_eq!(out.neighbour_in_scope(n(5), n(5), n(5)), Some(n(5)));
    assert_eq!(inc.neighbour_in_scope(n(5), n(5), n(5)), Some(n(5)));
}

// ── Differential check against an independent set model ─────────────────

#[derive(Debug, Clone)]
enum Op {
    Upsert(u64, u64, u8),
    Remove(u64, u64, u8),
    Clear(u64, u64),
    Redirect(u64, u64, u8, u64, u64),
}

fn op() -> impl Strategy<Value = Op> {
    // Few nodes and keys, so pairs fill, empty, collide and self-loop often.
    let node = 1u64..4;
    let key = 0u8..3;
    prop_oneof![
        (node.clone(), node.clone(), key.clone()).prop_map(|(s, t, k)| Op::Upsert(s, t, k)),
        (node.clone(), node.clone(), key.clone()).prop_map(|(s, t, k)| Op::Remove(s, t, k)),
        (node.clone(), node.clone()).prop_map(|(s, t)| Op::Clear(s, t)),
        (node.clone(), node.clone(), key, node.clone(), node)
            .prop_map(|(s, t, k, s2, t2)| Op::Redirect(s, t, k, s2, t2)),
    ]
}

/// The system under test: counts maintained only from the changes of the
/// pairs a commit writes, the way a commit maintains them.
#[derive(Default)]
struct Maintained {
    counts: BTreeMap<(u64, Direction, CardinalityMeasure), i64>,
}

impl Maintained {
    /// Count a commit that found `before` stored and leaves `after`: each
    /// identity of either is told to the change of its pair once.
    fn commit(&mut self, before: &Model, after: &Model) {
        let mut pairs: BTreeMap<(u64, u64), PairChange> = BTreeMap::new();
        for edge in before.edges.union(&after.edges) {
            let &(source, target, _) = edge;
            pairs
                .entry((source, target))
                .or_default()
                .note(before.edges.contains(edge), after.edges.contains(edge));
        }
        for ((source, target), change) in pairs {
            for (node, direction) in [(source, Direction::Outgoing), (target, Direction::Incoming)]
            {
                for measure in [
                    CardinalityMeasure::EdgeInstances,
                    CardinalityMeasure::DistinctNeighbours,
                ] {
                    *self.counts.entry((node, direction, measure)).or_default() +=
                        change.delta(measure);
                }
            }
        }
    }
}

/// The model: the edges as a plain set, counted by scanning it.
#[derive(Default, Clone)]
struct Model {
    edges: BTreeSet<(u64, u64, u8)>,
}

impl Model {
    fn apply(&mut self, op: &Op) {
        match *op {
            Op::Upsert(s, t, k) => {
                self.edges.insert((s, t, k));
            }
            Op::Remove(s, t, k) => {
                self.edges.remove(&(s, t, k));
            }
            Op::Clear(s, t) => self.edges.retain(|&(a, b, _)| (a, b) != (s, t)),
            Op::Redirect(s, t, k, s2, t2) => {
                let collides = self.edges.contains(&(s2, t2, k));
                if (s, t) != (s2, t2) && !collides && self.edges.remove(&(s, t, k)) {
                    self.edges.insert((s2, t2, k));
                }
            }
        }
    }

    fn scope(&self, node: u64, direction: Direction) -> Vec<IncidentInstance> {
        self.edges
            .iter()
            .filter_map(|&(s, t, k)| match direction {
                Direction::Outgoing if s == node => Some(at(t, &[k])),
                Direction::Incoming if t == node => Some(at(s, &[k])),
                _ => None,
            })
            .collect()
    }
}

proptest! {
    /// Counts maintained only from the changes of the pairs equal the counts
    /// of the model's set after every commit of one effect or several, in
    /// every scope, for both measures.
    #[test]
    fn maintained_counts_match_the_set_model(
        commits in proptest::collection::vec(proptest::collection::vec(op(), 1..5), 0..32),
    ) {
        let mut maintained = Maintained::default();
        let mut model = Model::default();
        for ops in &commits {
            let before = model.clone();
            for op in ops {
                model.apply(op);
            }
            maintained.commit(&before, &model);
            for node in 1..4 {
                for direction in [Direction::Outgoing, Direction::Incoming] {
                    let expected = IncidentCount::of_set(model.scope(node, direction));
                    for measure in [
                        CardinalityMeasure::EdgeInstances,
                        CardinalityMeasure::DistinctNeighbours,
                    ] {
                        let kept = maintained
                            .counts
                            .get(&(node, direction, measure))
                            .copied()
                            .unwrap_or(0);
                        prop_assert!(kept >= 0, "a count went negative: {ops:?}");
                        prop_assert_eq!(kept as u64, expected.of(measure), "{:?} {:?} {:?}", node, direction, measure);
                    }
                }
            }
        }
    }
}

/// The keys a descriptor's counts and coverage live under are its own:
/// another direction, measure, generation or type gives another prefix, a
/// node is read back from its count key, and a key of another descriptor is
/// not taken for one of these.
#[test]
fn every_descriptor_keeps_its_counts_under_its_own_keys() {
    let d = CardinalityDescriptor {
        edge_type: "OWNS".into(),
        direction: Direction::Outgoing,
        measure: CardinalityMeasure::EdgeInstances,
        bound: CardinalityBound::AtMostOne,
        schema_generation: 3,
    };
    let key = d.counter_key(n(42));
    assert!(key.starts_with(CARDINALITY_COUNTER_PREFIX));
    assert_eq!(d.counter_node(&key), Some(n(42)));

    let variants = [
        CardinalityDescriptor {
            direction: Direction::Incoming,
            ..d.clone()
        },
        CardinalityDescriptor {
            measure: CardinalityMeasure::DistinctNeighbours,
            ..d.clone()
        },
        CardinalityDescriptor {
            schema_generation: 4,
            ..d.clone()
        },
        CardinalityDescriptor {
            edge_type: "OWNS_X".into(),
            ..d.clone()
        },
    ];
    for other in &variants {
        assert_ne!(other.counter_prefix(), d.counter_prefix(), "{other:?}");
        assert_ne!(other.coverage_key(), d.coverage_key(), "{other:?}");
        assert_eq!(d.counter_node(&other.counter_key(n(42))), None, "{other:?}");
    }
    // The bound is not part of what is counted.
    let rebound = CardinalityDescriptor {
        bound: CardinalityBound::ExactlyOne,
        ..d.clone()
    };
    assert_eq!(rebound.counter_prefix(), d.counter_prefix());
    // A coverage key never lands among the profiles.
    assert!(!d.coverage_key().starts_with(CARDINALITY_PROFILE_PREFIX));
}

/// A discriminated instance's key reads back as its pair and identity; a
/// single edge's facet key, which has no identity part, and keys of other
/// families are not instance keys.
#[test]
fn instance_keys_read_back_as_their_pair() {
    use crate::graph::edge::{
        encode_edgeprop_key, split_discriminated_edgeprop_key as split,
        temporal_edgeprop_pair_prefix,
    };

    // A target whose bytes are ':' does not move where the type ends.
    let mut key = temporal_edgeprop_pair_prefix("KNOWS", n(1), n(0x3A3A));
    key.extend_from_slice(b"work");
    assert_eq!(
        split(&key),
        Some(("KNOWS".into(), n(1), n(0x3A3A), &b"work"[..]))
    );
    assert_eq!(split(&encode_edgeprop_key("KNOWS", n(1), n(2))), None);
    assert_eq!(split(b"adj:KNOWS:out:12345678"), None);
    assert_eq!(split(b"edgeprop:KNOWS"), None);
}

/// The counts of a type are not under the prefix of one whose name begins
/// with its own and a ':'.
#[test]
fn counts_of_a_type_are_apart_from_those_of_a_longer_name() {
    let of = |edge_type: &str| CardinalityDescriptor {
        edge_type: edge_type.into(),
        direction: Direction::Outgoing,
        measure: CardinalityMeasure::EdgeInstances,
        bound: CardinalityBound::AtLeastOne,
        schema_generation: 1,
    };
    let (short, long) = (of("OWNS"), of("OWNS:HALF"));
    assert!(!long.counter_prefix().starts_with(b"card:OWNS:"));
    assert!(
        !long
            .coverage_key()
            .starts_with(b"schema:cardinality_covered:OWNS:")
    );
    assert_eq!(short.counter_node(&long.counter_key(n(1))), None);
    assert_eq!(long.counter_node(&long.counter_key(n(1))), Some(n(1)));
}

/// A key takes the bytes it has and no more, whatever of the name is escaped,
/// and one written over another is the one made anew.
/// Bug prevented: the key was made without room for the node, so its
/// allocation doubled to the length of the name again.
#[test]
fn a_count_key_takes_no_more_than_its_length() {
    for name in ["OWNS".to_string(), "A:\u{1}".repeat(500)] {
        let d = CardinalityDescriptor {
            edge_type: name,
            direction: Direction::Outgoing,
            measure: CardinalityMeasure::EdgeInstances,
            bound: CardinalityBound::AtMostOne,
            schema_generation: 3,
        };
        let key = d.counter_key(n(42));
        assert_eq!(key.capacity(), key.len());
        assert_eq!(d.coverage_key().capacity(), d.coverage_key().len());
        assert_eq!(key[..d.counter_prefix().len()], d.counter_prefix());
        let mut written = vec![7; 3];
        d.write_counter_key(n(42), &mut written);
        assert_eq!(written, key);
    }
}

/// What a profile takes decoded is told before it is, and bytes that are none
/// tell nothing.
#[test]
fn a_profile_decodes_within_its_bound() {
    let of = |count: usize, len: usize| CardinalityProfile {
        discriminated: false,
        descriptors: (0..count)
            .map(|generation| CardinalityDescriptor {
                edge_type: "x".repeat(len),
                direction: Direction::Outgoing,
                measure: CardinalityMeasure::EdgeInstances,
                bound: CardinalityBound::AtMostOne,
                schema_generation: generation as u64,
            })
            .collect(),
    };
    for profile in [of(0, 0), of(1, 0), of(500, 1), of(4, 100_000)] {
        let bytes = profile.to_msgpack().unwrap();
        let decoded = CardinalityProfile::from_msgpack(&bytes).unwrap();
        let places = decoded.descriptors.capacity() * size_of::<CardinalityDescriptor>();
        let names: usize = decoded
            .descriptors
            .iter()
            .map(|d| d.edge_type.capacity())
            .sum();
        let bound = CardinalityProfile::decode_bound(&bytes).unwrap();
        assert!(
            places + names <= bound,
            "{} bytes over a bound of {bound}",
            places + names
        );
    }
    // More constraints told of than there are bytes: no room is told for them.
    for malformed in [&b""[..], b"\x92", b"\x92\xc3", b"\x92\xc3\xdc\xff\xff\x00"] {
        assert!(CardinalityProfile::decode_bound(malformed).is_err());
    }
}

/// The profile survives its encoding.
#[test]
fn a_profile_round_trips() {
    let profile = CardinalityProfile {
        discriminated: true,
        descriptors: vec![CardinalityDescriptor {
            edge_type: "OWNS".into(),
            direction: Direction::Incoming,
            measure: CardinalityMeasure::DistinctNeighbours,
            bound: CardinalityBound::AtLeastOne,
            schema_generation: 9,
        }],
    };
    let bytes = profile.to_msgpack().unwrap();
    assert_eq!(CardinalityProfile::from_msgpack(&bytes).unwrap(), profile);
    assert_eq!(
        encode_cardinality_profile_key("OWNS"),
        b"schema:cardinality:OWNS".to_vec()
    );
}
