use super::*;

fn make_map(entries: Vec<(&str, rmpv::Value)>) -> rmpv::Value {
    rmpv::Value::Map(
        entries
            .into_iter()
            .map(|(k, v)| (rmpv::Value::String(k.into()), v))
            .collect(),
    )
}

// --- SetPath tests ---

#[test]
fn set_path_single_level() {
    let mut doc = make_map(vec![("name", rmpv::Value::String("Alice".into()))]);
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["name".into()],
        value: rmpv::Value::String("Bob".into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![("name", rmpv::Value::String("Bob".into()))])
    );
}

#[test]
fn set_path_empty_path_replaces_root() {
    // SetPath with an empty path replaces the entire document at the root.
    // Used by e.g. ATTACH DOCUMENT when promoting a graph node back into a
    // single-segment nested property (`PropField(fid)` + empty subpath).
    let mut doc = make_map(vec![("old", rmpv::Value::Boolean(true))]);
    let replacement = make_map(vec![
        ("city", rmpv::Value::String("Prague".into())),
        ("zip", rmpv::Value::String("11000".into())),
    ]);
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec![],
        value: replacement.clone(),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, replacement);
}

#[test]
fn set_path_creates_intermediates() {
    let mut doc = make_map(vec![]);
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["config".into(), "network".into(), "ssid".into()],
        value: rmpv::Value::String("home".into()),
    };
    assert!(delta.apply(&mut doc));

    let result = super::super::document::extract_at_path(&doc, &["config", "network", "ssid"]);
    assert_eq!(result, rmpv::Value::String("home".into()));
}

#[test]
fn set_path_overwrites_existing() {
    let mut doc = make_map(vec![(
        "a",
        make_map(vec![("b", rmpv::Value::Integer(1.into()))]),
    )]);
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["a".into(), "b".into()],
        value: rmpv::Value::Integer(42.into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        super::super::document::extract_at_path(&doc, &["a", "b"]),
        rmpv::Value::Integer(42.into())
    );
}

#[test]
fn set_path_empty_path_replaces_any_root_value() {
    // Empty path replaces the root regardless of its prior shape —
    // nil, scalar, map, or array. Used by ATTACH DOCUMENT to promote
    // a graph node's properties into a single-segment nested field.
    let mut doc = rmpv::Value::Nil;
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec![],
        value: rmpv::Value::Integer(1.into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, rmpv::Value::Integer(1.into()));

    // And it replaces scalar roots just as well.
    let mut doc = rmpv::Value::String("stale".into());
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec![],
        value: rmpv::Value::Boolean(true),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, rmpv::Value::Boolean(true));
}

// --- DeletePath tests ---

#[test]
fn delete_path_removes_key() {
    let mut doc = make_map(vec![
        ("a", rmpv::Value::Integer(1.into())),
        ("b", rmpv::Value::Integer(2.into())),
    ]);
    let delta = DocDelta::DeletePath {
        target: PathTarget::Extra,
        path: vec!["a".into()],
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, make_map(vec![("b", rmpv::Value::Integer(2.into()))]));
}

#[test]
fn delete_path_nested() {
    let mut doc = make_map(vec![(
        "config",
        make_map(vec![
            ("a", rmpv::Value::Integer(1.into())),
            ("b", rmpv::Value::Integer(2.into())),
        ]),
    )]);
    let delta = DocDelta::DeletePath {
        target: PathTarget::Extra,
        path: vec!["config".into(), "a".into()],
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        super::super::document::extract_at_path(&doc, &["config", "b"]),
        rmpv::Value::Integer(2.into())
    );
    assert_eq!(
        super::super::document::extract_at_path(&doc, &["config", "a"]),
        rmpv::Value::Nil
    );
}

#[test]
fn delete_path_missing_is_noop() {
    let mut doc = make_map(vec![("a", rmpv::Value::Integer(1.into()))]);
    let delta = DocDelta::DeletePath {
        target: PathTarget::Extra,
        path: vec!["nonexistent".into()],
    };
    assert!(!delta.apply(&mut doc));
    assert_eq!(doc, make_map(vec![("a", rmpv::Value::Integer(1.into()))]));
}

// --- ArrayPush tests ---

#[test]
fn array_push_to_existing() {
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![rmpv::Value::String("a".into())]),
    )]);
    let delta = DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("b".into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![
                rmpv::Value::String("a".into()),
                rmpv::Value::String("b".into()),
            ])
        )])
    );
}

#[test]
fn array_push_creates_array() {
    let mut doc = make_map(vec![]);
    let delta = DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("first".into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![rmpv::Value::String("first".into())])
        )])
    );
}

// --- ArrayPull tests ---

#[test]
fn array_pull_removes_first_match() {
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![
            rmpv::Value::String("a".into()),
            rmpv::Value::String("b".into()),
            rmpv::Value::String("a".into()),
        ]),
    )]);
    let delta = DocDelta::ArrayPull {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("a".into()),
    };
    assert!(delta.apply(&mut doc));
    // Only first "a" removed.
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![
                rmpv::Value::String("b".into()),
                rmpv::Value::String("a".into()),
            ])
        )])
    );
}

#[test]
fn array_pull_missing_value_noop() {
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![rmpv::Value::String("a".into())]),
    )]);
    let delta = DocDelta::ArrayPull {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("z".into()),
    };
    assert!(!delta.apply(&mut doc));
}

// --- ArrayAddToSet tests ---

#[test]
fn add_to_set_adds_new() {
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![rmpv::Value::String("a".into())]),
    )]);
    let delta = DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("b".into()),
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![
                rmpv::Value::String("a".into()),
                rmpv::Value::String("b".into()),
            ])
        )])
    );
}

#[test]
fn add_to_set_skips_duplicate() {
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![rmpv::Value::String("a".into())]),
    )]);
    let delta = DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("a".into()),
    };
    assert!(!delta.apply(&mut doc));
    // Array unchanged.
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![rmpv::Value::String("a".into())])
        )])
    );
}

// --- Increment tests ---

#[test]
fn increment_integer() {
    let mut doc = make_map(vec![(
        "stats",
        make_map(vec![("views", rmpv::Value::Integer(10.into()))]),
    )]);
    let delta = DocDelta::Increment {
        target: PathTarget::Extra,
        path: vec!["stats".into(), "views".into()],
        amount: 5.0,
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        super::super::document::extract_at_path(&doc, &["stats", "views"]),
        rmpv::Value::Integer(15.into())
    );
}

#[test]
fn increment_float() {
    let mut doc = make_map(vec![("score", rmpv::Value::F64(1.5))]);
    let delta = DocDelta::Increment {
        target: PathTarget::Extra,
        path: vec!["score".into()],
        amount: 0.5,
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, make_map(vec![("score", rmpv::Value::F64(2.0))]));
}

#[test]
fn increment_from_nil() {
    let mut doc = make_map(vec![]);
    let delta = DocDelta::Increment {
        target: PathTarget::Extra,
        path: vec!["counter".into()],
        amount: 1.0,
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![("counter", rmpv::Value::Integer(1.into()))])
    );
}

#[test]
fn increment_fractional_promotes_to_float() {
    let mut doc = make_map(vec![("val", rmpv::Value::Integer(10.into()))]);
    let delta = DocDelta::Increment {
        target: PathTarget::Extra,
        path: vec!["val".into()],
        amount: 0.5,
    };
    assert!(delta.apply(&mut doc));
    assert_eq!(doc, make_map(vec![("val", rmpv::Value::F64(10.5))]));
}

// --- Encode/decode roundtrip ---

#[test]
fn encode_decode_roundtrip() {
    let deltas = vec![
        DocDelta::SetPath {
            target: PathTarget::Extra,
            path: vec!["a".into(), "b".into()],
            value: rmpv::Value::Integer(42.into()),
        },
        DocDelta::DeletePath {
            target: PathTarget::Extra,
            path: vec!["x".into()],
        },
        DocDelta::ArrayPush {
            target: PathTarget::Extra,
            path: vec!["tags".into()],
            value: rmpv::Value::String("new".into()),
        },
        DocDelta::ArrayPull {
            target: PathTarget::Extra,
            path: vec!["tags".into()],
            value: rmpv::Value::String("old".into()),
        },
        DocDelta::ArrayAddToSet {
            target: PathTarget::Extra,
            path: vec!["tags".into()],
            value: rmpv::Value::String("unique".into()),
        },
        DocDelta::Increment {
            target: PathTarget::Extra,
            path: vec!["count".into()],
            amount: 1.0,
        },
    ];

    for delta in &deltas {
        let encoded = delta.encode().expect("encode failed");
        assert_eq!(encoded[0], PREFIX_DOC_DELTA);
        let decoded = DocDelta::decode(&encoded[1..]).expect("decode failed");
        assert_eq!(&decoded, delta, "roundtrip failed for {delta:?}");

        // The same bytes from a buffer of the length told before.
        let len = delta.encoded_len().expect("a length");
        assert_eq!(len, encoded.len(), "{delta:?}");
        let sized = delta.encode_sized(len).expect("encode");
        assert_eq!((sized.capacity(), &sized), (len, &encoded), "{delta:?}");

        // What decoding takes is told from the bytes, and refused of fewer.
        let bound = DocDelta::decode_bound(&encoded[1..]).expect("a bound");
        assert!(bound as u64 >= decoded.value_bytes(), "{delta:?}: {bound}");
        for cut in 1..encoded.len() {
            DocDelta::decode_bound(&encoded[1..cut]).expect_err("bytes cut short");
        }
    }
}

// --- A path through a list ---

fn path(fields: &[&str]) -> Vec<String> {
    fields.iter().map(|f| (*f).to_string()).collect()
}

fn set(fields: &[&str], value: rmpv::Value) -> DocDelta {
    DocDelta::SetPath {
        target: PathTarget::Extra,
        path: path(fields),
        value,
    }
}

fn list_of_records() -> rmpv::Value {
    make_map(vec![(
        "ops",
        rmpv::Value::Array(vec![
            make_map(vec![
                ("node", rmpv::Value::from(1)),
                ("x", rmpv::Value::from(1)),
            ]),
            make_map(vec![("node", rmpv::Value::from(2))]),
        ]),
    )])
}

/// A number names the position of an element where the path stands in a
/// list: the write changes that element and nothing else of the list.
#[test]
fn a_number_in_a_list_is_a_position() {
    let mut doc = list_of_records();
    assert!(set(&["ops", "1", "node"], rmpv::Value::from(9)).apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "ops",
            rmpv::Value::Array(vec![
                make_map(vec![
                    ("node", rmpv::Value::from(1)),
                    ("x", rmpv::Value::from(1))
                ]),
                make_map(vec![("node", rmpv::Value::from(9))]),
            ]),
        )])
    );
    // The element itself is replaced by a write naming its position.
    assert!(set(&["ops", "0"], rmpv::Value::from(7)).apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "ops",
            rmpv::Value::Array(vec![
                rmpv::Value::from(7),
                make_map(vec![("node", rmpv::Value::from(9))]),
            ]),
        )])
    );
}

/// The same number is a field's name where the path stands in a map.
#[test]
fn a_number_in_a_map_is_a_field() {
    let mut doc = make_map(vec![(
        "groups",
        rmpv::Value::Array(vec![make_map(vec![(
            "7",
            make_map(vec![("ops", rmpv::Value::Array(vec![]))]),
        )])]),
    )]);
    let push = DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: path(&["groups", "0", "7", "ops"]),
        value: rmpv::Value::from(1),
    };
    assert!(push.apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "groups",
            rmpv::Value::Array(vec![make_map(vec![(
                "7",
                make_map(vec![(
                    "ops",
                    rmpv::Value::Array(vec![rmpv::Value::from(1)])
                )]),
            )])]),
        )])
    );
}

/// A delete through a list removes the field of the element it names, and
/// a delete naming a position removes that element.
#[test]
fn a_delete_reaches_into_and_removes_elements() {
    let mut doc = list_of_records();
    let remove = |fields: &[&str]| DocDelta::DeletePath {
        target: PathTarget::Extra,
        path: path(fields),
    };
    assert!(remove(&["ops", "0", "x"]).apply(&mut doc));
    assert!(remove(&["ops", "1"]).apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "ops",
            rmpv::Value::Array(vec![make_map(vec![("node", rmpv::Value::from(1))])]),
        )])
    );
}

/// A path that names nothing where it stands leaves the document as it
/// was, and a writer holding the document is told so before it writes: a
/// position past the list, a name in a list, anything below a scalar, a
/// push onto what is no list. Nothing standing in the way is replaced.
#[test]
fn a_path_that_leads_nowhere_changes_nothing() {
    let before = list_of_records();
    for fields in [
        &["ops", "2", "node"][..],
        &["ops", "first", "node"],
        &["ops", "01", "node"],
        &["ops", "0", "node", "deep"],
        &["ops", "5"],
    ] {
        let write = set(fields, rmpv::Value::from(1));
        assert_eq!(
            write.fits_at(Some(&before), &path(fields)),
            Err(Unfit::NotTraversable),
            "{fields:?}"
        );
        let mut doc = before.clone();
        assert!(!write.apply(&mut doc), "{fields:?}");
        assert_eq!(doc, before, "{fields:?}");
    }
    let push = |fields: &[&str]| DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: path(fields),
        value: rmpv::Value::from(1),
    };
    for fields in [&["ops", "0", "node"][..], &["ops", "0"]] {
        assert_eq!(
            push(fields).fits_at(Some(&before), &path(fields)),
            Err(Unfit::TypeMismatch),
            "{fields:?}"
        );
        let mut doc = before.clone();
        assert!(!push(fields).apply(&mut doc), "{fields:?}");
        assert_eq!(doc, before, "{fields:?}");
    }
    // A missing field of a map is made on the way, and a list where none
    // stands.
    for fields in [&["ops", "0", "meta", "by"][..], &["ops", "1", "node"]] {
        let write = set(fields, rmpv::Value::from(1));
        assert_eq!(
            write.fits_at(Some(&before), &path(fields)),
            Ok(()),
            "{fields:?}"
        );
        assert!(write.apply(&mut before.clone()), "{fields:?}");
    }
    assert_eq!(
        push(&["ops"]).fits_at(Some(&before), &path(&["ops"])),
        Ok(())
    );
    assert_eq!(
        push(&["tags"]).fits_at(Some(&before), &path(&["tags"])),
        Ok(())
    );
    assert!(push(&["tags"]).apply(&mut before.clone()));
}

/// What a list holds is found by value: a number whatever holds it, a map
/// whatever the order of its fields.
#[test]
fn add_to_set_and_pull_find_a_value_by_what_it_is() {
    let record = |first: &str, second: &str| {
        make_map(vec![
            (first, rmpv::Value::from(1)),
            (second, rmpv::Value::from(1)),
        ])
    };
    let mut doc = make_map(vec![(
        "tags",
        rmpv::Value::Array(vec![rmpv::Value::from(1), record("a", "b")]),
    )]);
    let add = |value: rmpv::Value| DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: path(&["tags"]),
        value,
    };
    assert!(
        !add(rmpv::Value::F64(1.0)).apply(&mut doc),
        "1.0 is the 1 held"
    );
    assert!(!add(record("b", "a")).apply(&mut doc), "the same fields");
    assert!(add(rmpv::Value::F64(1.5)).apply(&mut doc));
    let pull = |value: rmpv::Value| DocDelta::ArrayPull {
        target: PathTarget::Extra,
        path: path(&["tags"]),
        value,
    };
    assert!(pull(record("b", "a")).apply(&mut doc));
    assert!(pull(rmpv::Value::F64(1.0)).apply(&mut doc));
    assert_eq!(
        doc,
        make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![rmpv::Value::F64(1.5)])
        )])
    );
}

/// Nothing standing at a field, a stored null, a value of another kind and
/// a scalar on the way are four different things to a delta, and it leaves
/// the document as it was wherever it is refused.
#[test]
fn absent_null_wrong_kind_and_scalar_on_the_way_are_told_apart() {
    let doc = make_map(vec![
        ("qty", rmpv::Value::from(3)),
        ("counter", rmpv::Value::Nil),
        ("tags", rmpv::Value::Array(vec![rmpv::Value::from(3)])),
        ("meta", make_map(vec![])),
    ]);
    let at = |fields: &[&str]| path(fields);
    let pull = |fields: &[&str]| DocDelta::ArrayPull {
        target: PathTarget::Extra,
        path: at(fields),
        value: rmpv::Value::from(3),
    };
    let push = |fields: &[&str]| DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: at(fields),
        value: rmpv::Value::from(3),
    };
    let add = |fields: &[&str]| DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: at(fields),
        value: rmpv::Value::from(3),
    };
    let inc = |fields: &[&str]| DocDelta::Increment {
        target: PathTarget::Extra,
        path: at(fields),
        amount: 1.0,
    };
    let refused = |delta: &DocDelta, fields: &[&str], why: Unfit| {
        assert_eq!(
            delta.fits_at(Some(&doc), &at(fields)),
            Err(why),
            "{delta:?}"
        );
        let mut after = doc.clone();
        assert!(!delta.apply(&mut after), "{delta:?}");
        assert_eq!(after, doc, "{delta:?}");
    };
    // A value of another kind where the path ends; a stored null is one.
    for fields in [&["qty"][..], &["counter"], &["meta"]] {
        refused(&pull(fields), fields, Unfit::TypeMismatch);
        refused(&push(fields), fields, Unfit::TypeMismatch);
        refused(&add(fields), fields, Unfit::TypeMismatch);
    }
    for fields in [&["counter"][..], &["tags"], &["meta"]] {
        refused(&inc(fields), fields, Unfit::TypeMismatch);
    }
    // A scalar or a stored null on the way.
    for fields in [&["qty", "unit"][..], &["counter", "by"]] {
        refused(&pull(fields), fields, Unfit::NotTraversable);
        refused(&push(fields), fields, Unfit::NotTraversable);
        refused(&inc(fields), fields, Unfit::NotTraversable);
        refused(
            &set(fields, rmpv::Value::from(1)),
            fields,
            Unfit::NotTraversable,
        );
    }
    // Nothing standing there: a removal removes nothing, a write makes it.
    for fields in [&["absent"][..], &["meta", "absent"], &["absent", "deep"]] {
        assert_eq!(pull(fields).fits_at(Some(&doc), &at(fields)), Ok(()));
        let mut after = doc.clone();
        assert!(!pull(fields).apply(&mut after));
        assert_eq!(after, doc);
        for delta in [push(fields), add(fields), inc(fields)] {
            assert_eq!(delta.fits_at(Some(&doc), &at(fields)), Ok(()), "{delta:?}");
            assert!(delta.apply(&mut doc.clone()), "{delta:?}");
        }
    }
    let mut made = doc.clone();
    assert!(inc(&["absent", "deep"]).apply(&mut made));
    assert_eq!(
        DocDelta::value_at(&made, &at(&["absent", "deep"])),
        Some(&rmpv::Value::from(1))
    );
    // A set replaces what stands where its path ends, a null included.
    assert_eq!(
        set(&["counter"], rmpv::Value::from(1)).fits_at(Some(&doc), &at(&["counter"])),
        Ok(())
    );
    // A property without a value has no document: the write makes it, a
    // removal leaves it without.
    let mut none = None;
    assert_eq!(inc(&[]).fits_at(None, &[]), Ok(()));
    assert!(!pull(&["tags"]).apply_to_held(&mut none));
    assert_eq!(none, None);
    assert!(push(&["tags"]).apply_to_held(&mut none));
    assert_eq!(
        none,
        Some(make_map(vec![(
            "tags",
            rmpv::Value::Array(vec![rmpv::Value::from(3)])
        )]))
    );
    // A null the property itself holds is a value, not that absence:
    // nothing is written below it, and only a set of the property's own
    // value replaces it.
    let null = Some(rmpv::Value::Nil);
    for (delta, fields) in [
        (set(&["x"], rmpv::Value::from(1)), at(&["x"])),
        (push(&["tags"]), at(&["tags"])),
        (inc(&["n"]), at(&["n"])),
        (pull(&["tags"]), at(&["tags"])),
    ] {
        assert_eq!(
            delta.fits_at(null.as_ref(), &fields),
            Err(Unfit::NotTraversable),
            "{delta:?}"
        );
        let mut held = null.clone();
        assert!(!delta.apply_to_held(&mut held), "{delta:?}");
        assert_eq!(held, null, "{delta:?}");
    }
    assert_eq!(
        inc(&[]).fits_at(null.as_ref(), &[]),
        Err(Unfit::TypeMismatch)
    );
    let mut held = null.clone();
    assert!(set(&[], rmpv::Value::from(1)).apply_to_held(&mut held));
    assert_eq!(held, Some(rmpv::Value::from(1)));
}

// --- What a change allocates ---

/// The value at `path` of `doc`, as the bytes of its own list or map.
fn room_at(doc: &rmpv::Value, path: &[String]) -> u64 {
    let mut at = doc;
    for field in path {
        at = match at {
            rmpv::Value::Map(entries) => entries
                .iter()
                .find(|(key, _)| key.as_str() == Some(field))
                .map(|(_, value)| value)
                .expect("the path"),
            rmpv::Value::Array(items) => &items[field.parse::<usize>().expect("a position")],
            other => panic!("{other:?} on the way"),
        };
    }
    let slot = core::mem::size_of::<rmpv::Value>();
    (match at {
        rmpv::Value::Map(entries) => entries.capacity() * 2 * slot,
        rmpv::Value::Array(items) => items.capacity() * slot,
        _ => 0,
    }) as u64
}

/// A list of `len` numbers with room for `room`.
fn numbers(len: i64, room: usize) -> rmpv::Value {
    let mut items = Vec::with_capacity(room);
    items.extend((0..len).map(rmpv::Value::from));
    rmpv::Value::Array(items)
}

/// What a change takes is told before it is made: a full list or map moves
/// to one of twice the room, one with room to spare stays.
#[test]
fn the_growth_of_a_change_is_told_before_it() {
    let one = || rmpv::Value::from(-1);
    let push = |fields: &[&str]| DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: path(fields),
        value: one(),
    };
    for (len, room) in [(0, 0), (1, 1), (4, 4), (9, 9), (64, 64), (3, 4), (0, 1)] {
        let mut doc = make_map(vec![("list", numbers(len, room))]);
        for (delta, grown) in [
            (push(&["list"]), path(&["list"])),
            (set(&["name"], one()), path(&[])),
        ] {
            let before = room_at(&doc, &grown);
            let growth = delta.growth(Some(&doc));
            assert!(delta.apply(&mut doc), "{delta:?}");
            let after = room_at(&doc, &grown);
            if before == after {
                assert_eq!(growth, Growth::default(), "{delta:?} of {len} in {room}");
            } else {
                let name = if grown.is_empty() { "name".len() } else { 0 };
                assert_eq!(
                    growth.taken,
                    after + name as u64,
                    "{delta:?} of {len} in {room}"
                );
                assert_eq!(growth.freed, before, "{delta:?} of {len} in {room}");
            }
        }
    }
}

/// Where nothing stands, the maps down to the value are told, and what holds
/// them grows once; a change that leads nowhere, removes something or finds
/// its value present takes nothing.
#[test]
fn a_change_that_adds_nothing_grows_nothing() {
    let slot = core::mem::size_of::<rmpv::Value>() as u64;
    let deep = DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: path(&["a", "bc"]),
        value: rmpv::Value::Nil,
    };
    // Two maps of an entry each, their names, and the list of the value.
    assert_eq!(deep.growth(None).taken, 5 * slot + 3);
    // The document at hand is full: four entries for one, with the first name.
    let full = make_map(vec![("x", numbers(1, 1))]);
    let growth = deep.growth(Some(&full));
    assert_eq!(growth.taken, 4 * 2 * slot + 1 + 3 * slot + 2);
    assert_eq!(growth.freed, 2 * slot);
    assert_eq!(deep.growth_at(Some(&full), &path(&["x"])).taken, 4 * slot);

    let add = |value: i64| DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: path(&["x"]),
        value: rmpv::Value::from(value),
    };
    assert_eq!(add(0).growth(Some(&full)), Growth::default());
    assert_eq!(add(7).growth(Some(&full)).taken, 4 * slot);
    for nothing in [
        set(&["x", "7"], rmpv::Value::Nil),
        set(&["x", "0", "y"], rmpv::Value::Nil),
        set(&["x", "0"], rmpv::Value::Nil),
        set(&[], rmpv::Value::Nil),
        DocDelta::DeletePath {
            target: PathTarget::Extra,
            path: path(&["x"]),
        },
        DocDelta::ArrayPull {
            target: PathTarget::Extra,
            path: path(&["x"]),
            value: rmpv::Value::from(0),
        },
    ] {
        assert_eq!(
            nothing.growth(Some(&full)),
            Growth::default(),
            "{nothing:?}"
        );
    }
}

/// What a delta touches is read from its head alone, for every kind of it:
/// the property it targets, by id or by name, and no other. All undeclared
/// properties at once touch any name; a removal without a name, none.
#[test]
fn what_a_delta_touches_is_told_from_its_head() {
    let big = || rmpv::Value::String("v".repeat(1 << 16).into());
    let every = |target: PathTarget, name: &str| {
        let path = || vec![name.to_string(), "deep".to_string()];
        let key = || Some(name.to_string());
        [
            DocDelta::SetPath {
                target: target.clone(),
                path: path(),
                value: big(),
            },
            DocDelta::DeletePath {
                target: target.clone(),
                path: path(),
            },
            DocDelta::ArrayPush {
                target: target.clone(),
                path: path(),
                value: big(),
            },
            DocDelta::ArrayPull {
                target: target.clone(),
                path: path(),
                value: big(),
            },
            DocDelta::ArrayAddToSet {
                target: target.clone(),
                path: path(),
                value: big(),
            },
            DocDelta::Increment {
                target: target.clone(),
                path: path(),
                amount: 1.0,
            },
            DocDelta::RemoveProperty {
                target: target.clone(),
                key: key(),
            },
            DocDelta::SetProperty {
                target,
                key: key(),
                value: crate::graph::types::Value::Int(1),
            },
        ]
    };
    let touches = |delta: &DocDelta, fields: &[u32], names: &[&str]| {
        let operand = delta.encode().expect("encode");
        DocDelta::touches(&operand[1..], fields, names).expect("a delta")
    };
    for delta in every(PathTarget::PropField(70_000), "body") {
        assert!(touches(&delta, &[3, 70_000], &[]), "{:?}", delta.target());
        assert!(!touches(&delta, &[3], &["body"]), "its target is the id");
    }
    for delta in every(PathTarget::Extra, "body") {
        assert!(touches(&delta, &[], &["name", "body"]));
        assert!(!touches(&delta, &[1], &["name", "deep"]));
    }
    let whole = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec![],
        value: big(),
    };
    assert!(touches(&whole, &[], &["name"]));
    assert!(!touches(&whole, &[1], &[]));
    let nameless = DocDelta::RemoveProperty {
        target: PathTarget::Extra,
        key: None,
    };
    assert!(!touches(&nameless, &[], &["name"]));

    let operand = whole.encode().expect("encode");
    for cut in 1..4 {
        assert!(
            DocDelta::touches(&operand[1..cut], &[], &["name"]).is_err(),
            "cut at {cut}"
        );
    }
}
