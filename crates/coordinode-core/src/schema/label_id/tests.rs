use super::*;

fn id(raw: u32) -> LabelId {
    LabelId::new(raw).unwrap()
}

/// Id 0 is never an identity: records store `NonZeroU32`, and a zero read
/// from storage is corruption, not a label.
#[test]
fn zero_is_not_a_label_id() {
    assert_eq!(LabelId::new(0), None);
    assert_eq!(FIRST_LABEL_ID.get(), 1);
    assert_eq!(id(u32::MAX).next(), None, "the id space ends");
}

/// Every binding state survives the round trip, and the decoder refuses
/// bytes that are not a binding (wrong length, id 0, unknown state) rather
/// than reading them as one.
#[test]
fn binding_round_trips_and_refuses_garbage() {
    for state in [
        BindingState::Implicit,
        BindingState::Declared,
        BindingState::Retired,
    ] {
        let binding = LabelBinding {
            id: id(7),
            revision: 42,
            state,
        };
        assert_eq!(LabelBinding::decode(&binding.encode()), Some(binding));
    }
    let mut bytes = LabelBinding {
        id: id(7),
        revision: 1,
        state: BindingState::Declared,
    }
    .encode();
    bytes[12] = 9;
    assert_eq!(LabelBinding::decode(&bytes), None, "unknown state");
    assert_eq!(LabelBinding::decode(&[0u8; 13]), None, "id 0");
    assert_eq!(
        LabelBinding::decode(&1u64.to_be_bytes()),
        None,
        "a bare revision"
    );
}

/// Only a declared binding has a current definition, and a retired one no
/// longer names a live identity: the name resolves to nothing.
#[test]
fn binding_state_decides_definition_and_liveness() {
    let at = |state| LabelBinding {
        id: id(3),
        revision: 5,
        state,
    };
    assert_eq!(at(BindingState::Declared).declared_revision(), 5);
    assert_eq!(at(BindingState::Implicit).declared_revision(), 0);
    assert_eq!(at(BindingState::Retired).declared_revision(), 0);
    assert_eq!(at(BindingState::Implicit).live_id(), Some(id(3)));
    assert_eq!(at(BindingState::Retired).live_id(), None);
}

/// Identity record keys sort by id, so the newest identity issued is the
/// last record, and decode only keys of their own family.
#[test]
fn identity_keys_sort_by_id_and_decode() {
    assert!(label_id_key(id(255)) < label_id_key(id(256)));
    assert_eq!(decode_label_id_key(&label_id_key(id(9))), Some(id(9)));
    assert_eq!(decode_label_id_key(b"schema:label:User:1"), None);
    assert_eq!(
        decode_label_id_key(b"schema:label_id:\x00\x00\x00\x00"),
        None
    );
}

/// The records of one parent are exactly the keys under its prefix, sorted by
/// the implying type: a neighbouring id's records and other record families
/// are not among them.
#[test]
fn reverse_implication_keys_group_by_parent() {
    let key = implied_by_key(id(1), id(256));
    assert_eq!(decode_implied_by_key(&key), Some((id(1), id(256))));
    assert!(key.starts_with(&implied_by_prefix(id(1))));
    assert!(implied_by_key(id(1), id(255)) < key);
    assert!(key < implied_by_key(id(2), id(1)));
    assert!(!implied_by_key(id(256), id(1)).starts_with(&implied_by_prefix(id(1))));

    assert_eq!(decode_implied_by_key(&label_id_key(id(9))), None);
    assert_eq!(decode_implied_by_key(&implied_by_prefix(id(1))), None);
    assert_eq!(
        decode_implied_by_key(b"schema:implied_by:\x00\x00\x00\x01\x00\x00\x00\x00"),
        None,
        "id 0"
    );
}

/// An implication in force and a candidate's are told apart by the stored
/// bytes, the candidate's naming its operation; other lengths are damage.
#[test]
fn implication_state_round_trips_and_refuses_garbage() {
    for state in [
        ImplicationState::Active,
        ImplicationState::Candidate(GenerationId::from_raw(0)),
        ImplicationState::Candidate(GenerationId::from_raw(u64::MAX)),
    ] {
        assert_eq!(ImplicationState::decode(&state.encode()), Some(state));
    }
    assert_eq!(ImplicationState::decode(&[1]), None);
    assert_eq!(ImplicationState::decode(&[0; 9]), None);
}

/// A record stores an id as a plain MessagePack integer.
#[test]
fn label_id_serializes_as_an_integer() {
    let bytes = rmp_serde::to_vec(&id(5)).unwrap();
    assert_eq!(bytes, vec![5]);
    assert_eq!(rmp_serde::from_slice::<LabelId>(&bytes).unwrap(), id(5));
    assert!(rmp_serde::from_slice::<LabelId>(&[0]).is_err());
}
