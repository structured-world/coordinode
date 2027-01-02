use super::*;
use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::edge::{
    encode_adj_key_forward, encode_adj_key_reverse, encode_edgeprop_key,
};
use coordinode_core::graph::node::encode_node_key;

/// The buffer for relationship keys has room for the longest type met so far
/// as it is written, what its name has escaped included, and for a version
/// after it. A longer one takes the place of a shorter, with no room paid for
/// both, and is refused before it is taken when the budget lacks a byte of it;
/// a type there is room for takes no more. Bug prevented: the buffer grew
/// unpaid past the length of a name with a ':' or a U+0001 in it.
#[test]
fn a_relationship_key_is_paid_for_as_it_grows() {
    let long = ":\u{1}".repeat(10_000);
    let types = [String::from("LINKS"), "L".repeat(30_000), long.clone()];
    let [src, tgt] = [7, 8].map(NodeId::from_raw);
    let room = |edge_type: &str| edgeprop_instance_key_len(edge_type, 8) as u64;
    let longest = room(&long);

    let whole = QueryBudget::new(longest);
    let mut keys = EdgeKeys::on(&whole);
    assert_eq!(whole.memory_peak(), 0, "nothing is read yet");
    for edge_type in &types {
        keys.name_sole((edge_type, src, tgt)).expect("room for it");
        assert_eq!(keys.at.1, encode_edgeprop_key(edge_type, src, tgt));
        assert_eq!(whole.memory_used(), room(edge_type));
        assert_eq!(keys.at.1.capacity() as u64, room(edge_type));
    }
    let buffer = keys.at.1.as_ptr();
    for edge_type in types.iter().rev() {
        keys.name_sole((edge_type, tgt, src)).expect("room already");
        assert_eq!(keys.at.1, encode_edgeprop_key(edge_type, tgt, src));
    }
    assert_eq!(keys.at.1.as_ptr(), buffer, "the buffer was moved");
    assert_eq!(
        (whole.memory_used(), whole.memory_peak()),
        (longest, longest)
    );
    drop(keys);
    assert_eq!(whole.memory_used(), 0);

    let short = QueryBudget::new(longest - 1);
    let mut keys = EdgeKeys::on(&short);
    keys.name_sole(("LINKS", src, tgt)).expect("a short one");
    let refused = keys.name_sole((&long, src, tgt));
    assert!(
        matches!(refused, Err(BudgetStop::Memory { requested, used: 0, .. })
            if requested == longest),
        "{refused:?}"
    );
    assert_eq!((keys.at.1.capacity(), short.memory_used()), (0, 0));
    // What was refused is not taken for the type named last.
    keys.name_sole(("LINKS", src, tgt)).expect("a short again");
    assert_eq!(keys.at.1, encode_edgeprop_key("LINKS", src, tgt));
}

/// Each key is the one its relationship is stored under, whatever was named
/// before it: another pair, a type whose name is the escaped form of the last
/// one's, or a relationship told apart in another way. Bug prevented: the part
/// kept from the key before was taken for that of another type.
#[test]
fn a_key_owes_nothing_to_the_one_before() {
    use coordinode_core::graph::edge::{
        encode_discriminated_edgeprop_key, encode_temporal_edgeprop_key, push_edgeprop_type,
        temporal_edgeprop_pair_prefix,
    };
    use coordinode_core::graph::types::Value;
    let mut escaped = Vec::new();
    push_edgeprop_type(&mut escaped, "A:B");
    let escaped = escaped["edgeprop:".len()..escaped.len() - 1].to_vec();
    let escaped = String::from_utf8(escaped).expect("escaped as text");
    assert_ne!(escaped, "A:B");
    let types = ["A", "A:B", escaped.as_str(), "", "A"];
    let id = Value::Binary(vec![b':'; 40]);
    let instances = [
        EdgeInstance::Sole,
        EdgeInstance::StartingAt(-5),
        EdgeInstance::IdentifiedBy(id.clone()),
    ];
    let budget = QueryBudget::new(u64::MAX);
    let mut keys = EdgeKeys::on(&budget);
    for before in types {
        for edge_type in types {
            for (first, instance) in instances.iter().zip(instances.iter().cycle().skip(1)) {
                let [src, tgt] = [7, 8].map(NodeId::from_raw);
                keys.of((before, tgt, src), first).expect("a key");
                let expected = match instance {
                    EdgeInstance::Sole => encode_edgeprop_key(edge_type, src, tgt),
                    EdgeInstance::StartingAt(start) => {
                        encode_temporal_edgeprop_key(edge_type, src, tgt, *start)
                    }
                    EdgeInstance::IdentifiedBy(id) => {
                        encode_discriminated_edgeprop_key(edge_type, src, tgt, id).expect("a key")
                    }
                };
                let pair = (edge_type, src, tgt);
                assert_eq!(keys.of(pair, instance).expect("a key"), expected);

                let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
                let (from, end) = keys.range(pair, None).expect("a range");
                assert_eq!(from, prefix);
                assert!(end > [&prefix[..], &[0xff; 64]].concat().as_slice());
                assert_eq!(end.len(), prefix.len());
                let (from, end) = keys.range(pair, Some(9)).expect("a range");
                assert_eq!(from, prefix);
                assert_eq!(end, encode_temporal_edgeprop_key(edge_type, src, tgt, 10));
                let (_, end) = keys.range(pair, Some(i64::MAX)).expect("a range");
                let last = encode_temporal_edgeprop_key(edge_type, src, tgt, i64::MAX);
                assert!(end > last.as_slice(), "the last version is within");
            }
        }
    }
}

/// The end of a range takes room for itself, not for the longest key made
/// before it, and what was taken serves the ranges after. Bug prevented: a
/// short range after a long discriminator took a second buffer as long.
#[test]
fn a_range_takes_no_room_for_a_longer_key_before_it() {
    use coordinode_core::graph::types::Value;
    const LONG: usize = 30_000;
    let pair = ("LINKS", NodeId::from_raw(7), NodeId::from_raw(8));
    let budget = QueryBudget::new(u64::MAX);
    let mut keys = EdgeKeys::on(&budget);
    let long = EdgeInstance::IdentifiedBy(Value::Binary(vec![1; LONG]));
    keys.of(pair, &long).expect("a key");
    let one = budget.memory_used();
    assert!(one > LONG as u64);
    let dated = edgeprop_instance_key_len("LINKS", 8) as u64;
    for upper in [Some(5), None, Some(9)] {
        keys.range(pair, upper).expect("a range");
        assert_eq!(budget.memory_used(), one + dated, "{upper:?}");
    }
    assert_eq!(budget.memory_peak(), one + dated);
}

/// The room for the keys of adjacency lists is that of the longest one as it
/// is written, refused before it is taken when the budget lacks a byte of it.
/// The key of one list after another, of whichever type, node and side, is
/// made in it. Bug prevented: the buffer was not paid for, and grew past the
/// length of a name with a ':' or a U+0001 in it.
#[test]
fn the_longest_adjacency_key_is_paid_for_once() {
    let long = ":\u{1}".repeat(10_000);
    let types = [String::from("LINKS"), long.clone(), "L".repeat(30_000)];
    let node = NodeId::from_raw(7);
    let room_on = |side| {
        let ample = QueryBudget::new(u64::MAX);
        let mut held = ample.empty_charge();
        AdjacencyKey::paid_by(&types, side, &mut held).expect("room for it");
        held.bytes()
    };
    let outgoing = encode_adj_key_forward(&long, node).len() as u64;
    let incoming = encode_adj_key_reverse(&long, node).len() as u64;
    assert_eq!(room_on(AdjDirection::Out), outgoing);
    assert_eq!(room_on(AdjDirection::In), incoming);

    let short = QueryBudget::new(outgoing - 1);
    let refused = AdjacencyKey::paid_by(&types, AdjDirection::Out, &mut short.empty_charge());
    assert!(
        matches!(refused.err(), Some(BudgetStop::Memory { requested, used: 0, .. })
            if requested == outgoing)
    );
    assert_eq!(short.memory_peak(), 0);

    let whole = QueryBudget::new(outgoing);
    let mut held = whole.empty_charge();
    let mut key = AdjacencyKey::paid_by(&types, AdjDirection::Out, &mut held).expect("room");
    let buffer = key.key.as_ptr();
    for edge_type in types.iter().chain(types.iter().rev()) {
        let forward = encode_adj_key_forward(edge_type, node);
        assert_eq!(key.of(edge_type, node, AdjDirection::Out), forward);
        let reverse = encode_adj_key_reverse(edge_type, node);
        assert_eq!(key.of(edge_type, node, AdjDirection::In), reverse);
    }
    assert_eq!(key.key.as_ptr(), buffer, "the buffer was moved");
    assert_eq!(key.key.capacity() as u64, held.bytes());
}

/// The room for a node's key is that of any node, paid for before it is taken.
#[test]
fn a_node_key_is_paid_for_once() {
    let short = QueryBudget::new(NODE_KEY_LEN as u64 - 1);
    let refused = NodeRecordKey::paid_by(&mut short.empty_charge()).err();
    assert!(
        matches!(refused, Some(BudgetStop::Memory { .. })),
        "{refused:?}"
    );

    let whole = QueryBudget::new(NODE_KEY_LEN as u64);
    let mut held = whole.empty_charge();
    let mut key = NodeRecordKey::paid_by(&mut held).expect("room for it");
    for (shard, node) in [(0, 0), (u16::MAX, u64::MAX), (1, 9)] {
        let node = NodeId::from_raw(node);
        key.set(shard, node);
        assert_eq!(key.at.1, encode_node_key(shard, node));
    }
    assert_eq!(key.at.1.capacity() as u64, held.bytes());
}
