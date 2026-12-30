//! Which nodes a loss between two places of the tree takes in.

use coordinode_storage::engine::vector_keys::encode_vec_f32_key;

use super::*;

fn nodes(low: u64, high: u64) -> Option<(NodeId, NodeId)> {
    Some((NodeId::from_raw(low), NodeId::from_raw(high)))
}

/// A loss that spans indexes takes the tail of the first, the head of the last
/// and all of those between. Cut anywhere shorter, a lost vector is not given
/// back and the repair still ends well.
#[test]
fn a_loss_across_indexes_takes_all_of_those_between() {
    let (first, last) = ((1, 5, 40), (3, 2, 7));
    for (index, taken) in [
        ((1, 4), None),
        ((1, 5), nodes(40, u64::MAX)),
        // The same label's next property, and one of the label between.
        ((1, 6), nodes(0, u64::MAX)),
        ((2, 9), nodes(0, u64::MAX)),
        ((3, 1), nodes(0, u64::MAX)),
        ((3, 2), nodes(0, 7)),
        ((3, 3), None),
        ((4, 0), None),
    ] {
        assert_eq!(nodes_between(first, last, index), taken, "{index:?}");
    }
}

/// Inside one index both ends bound the nodes, and are taken in.
#[test]
fn a_loss_inside_one_index_takes_the_nodes_of_both_ends() {
    assert_eq!(nodes_between((1, 5, 4), (1, 5, 9), (1, 5)), nodes(4, 9));
    assert_eq!(nodes_between((1, 5, 4), (1, 5, 4), (1, 5)), nodes(4, 4));
    assert_eq!(nodes_between((1, 5, 4), (1, 5, 9), (1, 6)), None);
}

/// Ranges are taken as they are only when every end is the key of a vector:
/// one that tells no place leaves none out.
#[test]
fn a_loss_at_no_known_place_takes_everything() {
    let everything = vec![((0, 0, 0), (u32::MAX, u32::MAX, u64::MAX))];
    let known = (
        encode_vec_f32_key(1, 5, 4).to_vec(),
        encode_vec_f32_key(3, 2, 7).to_vec(),
    );
    let unknown = (known.0.clone(), b"no key of a vector".to_vec());
    assert_eq!(
        lost_places(Some(std::slice::from_ref(&known))),
        [((1, 5, 4), (3, 2, 7))]
    );
    assert_eq!(lost_places(None), everything);
    assert_eq!(lost_places(Some(&[known, unknown])), everything);
}
