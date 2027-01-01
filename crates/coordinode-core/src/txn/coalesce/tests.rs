use super::*;
use crate::txn::proposal::PartitionId;

fn k(id: u64) -> Vec<u8> {
    id.to_be_bytes().to_vec()
}
fn del(p: PartitionId, id: u64) -> Mutation {
    Mutation::Delete {
        partition: p,
        key: k(id),
    }
}
fn put(p: PartitionId, id: u64) -> Mutation {
    Mutation::Put {
        partition: p,
        key: k(id),
        value: b"v".to_vec(),
    }
}
fn range(p: PartitionId, start: u64, end_incl: u64) -> Mutation {
    Mutation::RemoveRange {
        partition: p,
        start: k(start),
        end: k(end_incl + 1),
    }
}

#[test]
fn dense_run_becomes_one_range() {
    // The user's case: deleting all relationships -> a consecutive key run.
    let muts: Vec<Mutation> = (56783..=56984)
        .map(|i| del(PartitionId::EdgeProp, i))
        .collect();
    let out = coalesce_delete_mutations(muts, 4);
    assert_eq!(out, vec![range(PartitionId::EdgeProp, 56783, 56984)]);
}

#[test]
fn run_never_crosses_a_gap() {
    // 1,2,3 gap 5,6,7 -> two ranges; key 4 is never covered.
    let muts = vec![
        del(PartitionId::Adj, 1),
        del(PartitionId::Adj, 2),
        del(PartitionId::Adj, 3),
        del(PartitionId::Adj, 5),
        del(PartitionId::Adj, 6),
        del(PartitionId::Adj, 7),
    ];
    let out = coalesce_delete_mutations(muts, 3);
    assert_eq!(
        out,
        vec![range(PartitionId::Adj, 1, 3), range(PartitionId::Adj, 5, 7)]
    );
}

#[test]
fn non_delete_mutations_break_runs_and_pass_through() {
    // A Put between deletes is a run boundary and is preserved in order.
    let muts = vec![
        del(PartitionId::Node, 1),
        del(PartitionId::Node, 2),
        put(PartitionId::Node, 3),
        del(PartitionId::Node, 4),
        del(PartitionId::Node, 5),
    ];
    let out = coalesce_delete_mutations(muts, 2);
    assert_eq!(
        out,
        vec![
            range(PartitionId::Node, 1, 2),
            put(PartitionId::Node, 3),
            range(PartitionId::Node, 4, 5),
        ]
    );
}

#[test]
fn different_partitions_break_runs() {
    let muts = vec![
        del(PartitionId::Node, 1),
        del(PartitionId::Adj, 2),
        del(PartitionId::Adj, 3),
    ];
    let out = coalesce_delete_mutations(muts, 2);
    // Node singleton stays a point; the two Adj deletes coalesce.
    assert_eq!(
        out,
        vec![del(PartitionId::Node, 1), range(PartitionId::Adj, 2, 3)]
    );
}

#[test]
fn threshold_gates_short_runs() {
    let muts: Vec<Mutation> = (10..=12).map(|i| del(PartitionId::Idx, i)).collect();
    assert_eq!(
        coalesce_delete_mutations(muts.clone(), 4),
        vec![
            del(PartitionId::Idx, 10),
            del(PartitionId::Idx, 11),
            del(PartitionId::Idx, 12)
        ]
    );
    assert_eq!(
        coalesce_delete_mutations(muts, 3),
        vec![range(PartitionId::Idx, 10, 12)]
    );
}

#[test]
fn different_lengths_never_coalesce() {
    let short = Mutation::Delete {
        partition: PartitionId::Node,
        key: 1u32.to_be_bytes().to_vec(),
    };
    let long = del(PartitionId::Node, 2);
    let out = coalesce_delete_mutations(vec![short.clone(), long.clone()], 2);
    assert_eq!(out, vec![short, long]);
}

#[test]
fn all_ff_tail_stays_points() {
    let prev = Mutation::Delete {
        partition: PartitionId::Node,
        key: {
            let mut v = vec![0xFFu8; 8];
            v[7] = 0xFE;
            v
        },
    };
    let max = Mutation::Delete {
        partition: PartitionId::Node,
        key: vec![0xFFu8; 8],
    };
    let out = coalesce_delete_mutations(vec![prev.clone(), max.clone()], 2);
    assert_eq!(out, vec![prev, max]);
}

/// DERIVED work keeps naming the record it derives from when runs before
/// that record fold into ranges: its position is renumbered, not kept.
#[test]
fn derived_record_sources_follow_their_record() {
    use crate::index::derive::{IndexInterpretation, KEY_CODEC};
    use crate::txn::proposal::{DerivedIndexWork, DerivedSource, IndexBinding};
    let derive = |ordinal| {
        Mutation::Derive(DerivedIndexWork {
            binding: IndexBinding {
                epoch: 1,
                interpretation: IndexInterpretation {
                    codec: KEY_CODEC,
                    generation: crate::index::identity::GenerationId::from_raw(1),
                    unique: false,
                    sparse: false,
                    properties: Vec::new(),
                    filter: None,
                },
            },
            node_id: 9,
            valid_from: None,
            old: None,
            new: DerivedSource::UnitRecord(ordinal),
        })
    };
    let muts = vec![
        put(PartitionId::Node, 1),
        del(PartitionId::Adj, 1),
        del(PartitionId::Adj, 2),
        del(PartitionId::Adj, 3),
        del(PartitionId::Adj, 4),
        put(PartitionId::Node, 9),
        del(PartitionId::Idx, 5),
        del(PartitionId::Idx, 6),
        derive(5),
        derive(0),
    ];
    let out = coalesce_delete_mutations(muts, 2);
    assert_eq!(
        out,
        vec![
            put(PartitionId::Node, 1),
            range(PartitionId::Adj, 1, 4),
            put(PartitionId::Node, 9),
            range(PartitionId::Idx, 5, 6),
            derive(2),
            derive(0),
        ]
    );
}

#[test]
fn empty_passes_through() {
    assert!(coalesce_delete_mutations(vec![], 4).is_empty());
}

/// What is kept keeps its bytes where they are, whatever folds before it.
/// Bug prevented: a commit held every record it wrote twice while its unit was
/// sealed.
#[test]
fn what_is_kept_is_moved_not_copied() {
    fn buffers(mutation: &Mutation) -> Vec<*const u8> {
        match mutation {
            Mutation::Put { key, value, .. } => vec![key.as_ptr(), value.as_ptr()],
            Mutation::Merge { key, operand, .. } => vec![key.as_ptr(), operand.as_ptr()],
            Mutation::Delete { key, .. } => vec![key.as_ptr()],
            Mutation::RemoveRange { start, end, .. } => vec![start.as_ptr(), end.as_ptr()],
            other => panic!("{other:?} is not in the unit"),
        }
    }
    let muts = vec![
        put(PartitionId::Node, 1),
        del(PartitionId::Adj, 1),
        del(PartitionId::Adj, 2),
        del(PartitionId::Adj, 3),
        put(PartitionId::Node, 2),
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: k(9),
            operand: b"o".to_vec(),
        },
        del(PartitionId::Adj, 7),
        range(PartitionId::Idx, 1, 9),
    ];
    let before: Vec<_> = muts.iter().map(buffers).collect();
    let out = coalesce_delete_mutations(muts.clone(), 3);
    assert_eq!(
        out,
        vec![
            muts[0].clone(),
            range(PartitionId::Adj, 1, 3),
            muts[4].clone(),
            muts[5].clone(),
            muts[6].clone(),
            muts[7].clone(),
        ]
    );
    let after: Vec<_> = coalesce_delete_mutations(muts, 3)
        .iter()
        .map(buffers)
        .collect();
    let mut expected = before.clone();
    // The range is made of the ends of its run.
    expected.splice(1..4, [vec![before[1][0], before[3][0]]]);
    assert_eq!(after, expected);
}

/// A run whose last key ends in `0xFF` carries into the bytes before it, and
/// one that cannot carry stays whole beside a run that folds.
#[test]
fn a_run_ends_with_the_key_after_its_last() {
    let last = |id| del(PartitionId::Node, id);
    let carried: Vec<Mutation> = (0xFD..=0xFF).map(last).collect();
    assert_eq!(
        coalesce_delete_mutations(carried, 3),
        vec![range(PartitionId::Node, 0xFD, 0xFF)]
    );
    let across: Vec<Mutation> = (0xFE..=0x101).map(last).collect();
    assert_eq!(
        coalesce_delete_mutations(across, 3),
        vec![range(PartitionId::Node, 0xFE, 0x101)]
    );
    let folds = [1, 2, 3].map(last);
    let stays = [u64::MAX - 2, u64::MAX - 1, u64::MAX].map(last);
    let muts = [folds.as_slice(), &stays, &[put(PartitionId::Node, 5)]].concat();
    let mut expected = vec![range(PartitionId::Node, 1, 3)];
    expected.extend(stays);
    expected.push(put(PartitionId::Node, 5));
    assert_eq!(coalesce_delete_mutations(muts, 3), expected);
}
