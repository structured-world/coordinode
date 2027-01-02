use super::*;

fn equal_hash(value: &Value) -> u64 {
    use core::hash::Hasher as _;
    let mut state = rustc_hash::FxHasher::default();
    let Ok(()) = value.hash_equal(&mut state, &mut Unmetered);
    state.finish()
}

/// The path of one relationship `R` from node 1 to node 2, identified by
/// `discriminator`.
fn path_over(discriminator: Option<Value>) -> Value {
    Value::Path(PathValue {
        nodes: vec![1, 2],
        rels: vec![PathRel {
            edge_type: "R".into(),
            source: 1,
            target: 2,
            discriminator,
        }],
    })
}

/// Paths over different relationships of one pair are different paths, one
/// identified by an empty value and one not identified by any among them:
/// they compare and hash apart, and each keeps its identifier as a document.
#[test]
fn a_path_is_told_from_another_by_the_identifiers_of_its_relationships() {
    let ids = [
        None,
        Some(Value::Binary(vec![])),
        Some(Value::Binary(vec![0; 16])),
        Some(Value::String(String::new())),
    ];
    for (i, one) in ids.iter().enumerate() {
        for (j, other) in ids.iter().enumerate() {
            let (a, b) = (path_over(one.clone()), path_over(other.clone()));
            assert_eq!(a == b, i == j, "{one:?} and {other:?}");
            assert_eq!(
                equal_hash(&a) == equal_hash(&b),
                i == j,
                "{one:?} and {other:?}"
            );
        }
        let document = path_over(one.clone()).to_rmpv();
        let stored = document["rels"][0]
            .as_map()
            .expect("a relationship is a map")
            .iter()
            .find(|(key, _)| key.as_str() == Some("discriminator"))
            .map(|(_, value)| value.clone());
        assert_eq!(stored, one.as_ref().map(Value::to_rmpv));
    }
    // What the identifier allocated is held by the path.
    let without = path_over(None).held_bytes();
    let with = path_over(Some(Value::Binary(vec![0; 10_000]))).held_bytes();
    assert!(with >= without + 10_000, "{with} over {without}");
}

/// A document in a list or a map is compared as it is outside one: its fields
/// by name at every level, and with a map holding the same ones. The list
/// itself goes by position, one in a document too, and declares nothing for
/// what it was made of. Bug prevented: inside a list or a map documents were
/// compared as they were stored, so `n.meta = $m` held and `[n.meta] = [$m]`
/// did not.
#[test]
fn a_document_inside_a_list_or_a_map_compares_by_its_fields() {
    let doc = |fields: &[(&str, rmpv::Value)]| {
        let named = fields
            .iter()
            .map(|(name, value)| ((*name).into(), value.clone()));
        rmpv::Value::Map(named.collect())
    };
    let inner = [("x", 1.into()), ("y", 2.into())];
    let swapped = [("y", 2.into()), ("x", 1.into())];
    let around = |inner: rmpv::Value| rmpv::Value::Array(vec![inner, 3.into()]);
    let stored = Value::Document(doc(&[("a", around(doc(&inner))), ("b", "t".into())]));
    let permuted = Value::Document(doc(&[("b", "t".into()), ("a", around(doc(&swapped)))]));
    let map = Value::Map(
        [
            (
                "a".to_owned(),
                Value::Array(vec![
                    Value::Map(
                        [
                            ("x".to_owned(), Value::Int(1)),
                            ("y".to_owned(), Value::Int(2)),
                        ]
                        .into(),
                    ),
                    Value::Int(3),
                ]),
            ),
            ("b".to_owned(), Value::String("t".into())),
        ]
        .into(),
    );
    // The members of the list inside stand the other way round.
    let moved = rmpv::Value::Array(vec![3.into(), doc(&inner)]);
    let moved = Value::Document(doc(&[("a", moved), ("b", "t".into())]));
    let changed = Value::Document(doc(&[("a", around(doc(&inner))), ("b", "u".into())]));

    let in_list = |value: &Value| Value::Array(vec![value.clone()]);
    let in_map = |value: &Value| Value::Map([("v".to_owned(), value.clone())].into());
    let in_both = |value: &Value| in_list(&in_map(value));
    let itself = |value: &Value| value.clone();
    let wraps: [&dyn Fn(&Value) -> Value; 4] = [&itself, &in_list, &in_map, &in_both];
    for wrap in wraps {
        for (one, other) in [(&stored, &permuted), (&stored, &map), (&permuted, &map)] {
            let (one, other) = (wrap(one), wrap(other));
            assert!(one.same_value(&other), "{one:?} and {other:?}");
            assert!(other.same_value(&one), "{other:?} and {one:?}");
        }
        for other in [&moved, &changed] {
            for one in [&stored, &permuted, &map] {
                let (one, other) = (wrap(one), wrap(other));
                assert!(!one.same_value(&other), "{one:?} and {other:?}");
                assert!(!other.same_value(&one), "{other:?} and {one:?}");
            }
        }
    }

    // A list around them goes by position.
    let pair = |a: &Value, b: &Value| Value::Array(vec![a.clone(), b.clone()]);
    assert!(pair(&stored, &moved).same_value(&pair(&map, &moved)));
    assert!(!pair(&stored, &moved).same_value(&pair(&moved, &stored)));
}

/// Comparing documents that stand in a list is paid for as outside one: what
/// putting their fields in order takes is refused when it does not fit, a
/// comparison that was stopped ends, and nothing stays held after either.
#[test]
fn documents_inside_a_list_are_compared_within_the_budget() {
    use crate::budget::{BatchedWork, BudgetStop, CHECK_EVERY, QueryBudget};
    const NONE: &[&[&str]] = &[];
    const FIELDS: i64 = 16 * CHECK_EVERY as i64;
    let field = |at: i64| (rmpv::Value::from(at.to_string()), at.into());
    let ascending = rmpv::Value::Map((0..FIELDS).map(field).collect());
    let descending = rmpv::Value::Map((0..FIELDS).rev().map(field).collect());
    let list = |document: rmpv::Value| Value::Array(vec![Value::Document(document)]);
    let (one, other) = (list(ascending), list(descending));

    let within = QueryBudget::new(u64::MAX);
    let mut compared = BatchedWork::new(&within);
    assert_eq!(
        one.same_value_metered(&other, NONE, &mut compared),
        Ok(true)
    );
    compared.hand_over().expect("not cancelled");
    assert!(within.work_done() >= FIELDS as u64, "every field counts");
    assert_eq!(within.memory_used(), 0, "nothing stays held");
    // The fields of both sides are put in order beside them, not copied.
    let peak = within.memory_peak();
    assert!(peak > 0 && peak < one.held_bytes(), "{peak}");

    let short = QueryBudget::new(peak - 1);
    let refused = one.same_value_metered(&other, NONE, &mut BatchedWork::new(&short));
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert_eq!(short.memory_used(), 0);

    let stopped = QueryBudget::new(u64::MAX);
    stopped.cancel();
    let ended = one.same_value_metered(&other, NONE, &mut BatchedWork::new(&stopped));
    assert_eq!(ended, Err(BudgetStop::Cancelled));
    assert!(stopped.work_done() <= 2 * CHECK_EVERY);
    assert_eq!(stopped.memory_used(), 0);
}

/// A copy of a document made for a query is the document, whatever is in it,
/// takes what was measured for it, and counts as much work as measuring did. A
/// stopped one ends at once.
#[test]
fn a_document_is_copied_as_measured() {
    use crate::budget::{BatchedWork, BudgetStop, CHECK_EVERY, QueryBudget};
    // A string of one byte that is no text; through serde it would be binary.
    let not_text = rmpv::decode::read_value(&mut &[0xa1, 0xff][..]).expect("a value");
    assert!(
        matches!(&not_text, rmpv::Value::String(text) if !text.is_str()),
        "{not_text:?}"
    );
    let mut roomy = Vec::with_capacity(64);
    roomy.extend([rmpv::Value::Nil, 1.5.into(), true.into(), not_text]);
    let document = rmpv::Value::Map(vec![
        ("list".into(), rmpv::Value::Array(roomy)),
        ("bytes".into(), rmpv::Value::Binary(vec![7; 9])),
        ("ext".into(), rmpv::Value::Ext(5, vec![1, 2])),
        (u64::MAX.into(), rmpv::Value::Map(Vec::new())),
    ]);
    let budget = QueryBudget::new(0);
    let mut work = BatchedWork::new(&budget);
    let bytes = document_copied_bytes_metered(&document, &mut work).expect("not stopped");
    let measuring = work.pause();
    let mut work = BatchedWork::new(&budget);
    let copy = document_copied(&document, &mut work).expect("not stopped");
    assert_eq!(copy, document);
    assert_eq!(work.pause(), measuring);
    assert_eq!(document_held_bytes(&copy, &mut Unmetered), Ok(bytes));
    assert!(document_held_bytes(&document, &mut Unmetered) > Ok(bytes));

    let large = rmpv::Value::Array(vec![1.into(); 16 * CHECK_EVERY as usize]);
    let stopped = QueryBudget::new(0);
    stopped.cancel();
    let ended = document_copied(&large, &mut BatchedWork::new(&stopped));
    assert_eq!(ended, Err(BudgetStop::Cancelled));
    assert!(stopped.work_done() <= 2 * CHECK_EVERY);
}

/// Comparing large lists and maps nothing is declared in is counted member by
/// member, documents in them as well, so it ends where the statement is
/// stopped. Without documents it answers as `==` does, counted or not. A value
/// that is neither counts for nothing. Bug prevented: two lists were compared
/// to their end whatever became of the statement.
#[test]
fn comparing_lists_and_maps_is_counted_and_answers_as_equality() {
    use crate::budget::{BatchedWork, BudgetStop, CHECK_EVERY, QueryBudget};
    const NONE: &[&[&str]] = &[];
    const MEMBERS: u64 = 64 * CHECK_EVERY;
    let numbers = || (0..MEMBERS as i64).map(Value::Int);
    let list = Value::Array(numbers().collect());
    let fields = numbers().enumerate().map(|(at, n)| (at.to_string(), n));
    let map = Value::Map(fields.collect());
    let documents = Value::Array(vec![
        Value::Document(list.to_rmpv()),
        Value::Document(map.to_rmpv()),
    ]);
    let counted = |a: &Value, b: &Value, cancelled: bool| {
        let budget = QueryBudget::new(0);
        if cancelled {
            budget.cancel();
        }
        let mut compared = BatchedWork::new(&budget);
        let same = a.same_value_metered(b, NONE, &mut compared);
        if same.is_ok() {
            compared.hand_over().expect("not cancelled");
        }
        (same, budget.work_done())
    };
    for value in [&list, &map, &documents] {
        let (same, work) = counted(value, &value.clone(), false);
        assert_eq!(same, Ok(true));
        assert!(work >= MEMBERS, "{work}: every member counts");
        let (stopped, work) = counted(value, &value.clone(), true);
        assert_eq!(stopped, Err(BudgetStop::Cancelled));
        assert!(work <= 2 * CHECK_EVERY, "{work}: it ended at once");
    }

    let of = |items: &[Value]| Value::Array(items.to_vec());
    let entry = |key: &str, value: Value| Value::Map([(key.to_owned(), value)].into());
    let (one, two) = (Value::Int(1), Value::Int(2));
    let values = [
        of(&[one.clone(), two.clone()]),
        of(&[two.clone(), one.clone()]),
        of(std::slice::from_ref(&one)),
        of(&[Value::Float(1.0), two.clone()]),
        of(&[Value::Float(f64::NAN)]),
        entry("a", one.clone()),
        entry("b", one.clone()),
        entry("a", two),
        of(&[entry("a", one.clone())]),
        of(&[entry("b", one)]),
    ];
    for a in &values {
        for b in &values {
            assert_eq!(counted(a, b, false).0, Ok(a == b), "{a:?} and {b:?}");
        }
    }
    let text = Value::String("x".repeat(1 << 20));
    assert_eq!(counted(&text, &text.clone(), true), (Ok(true), 0));
}

/// What a stored copy takes is told from the value before it is made, whatever
/// the map holds: the charge is what the copy then holds, no room to spare.
/// Bug prevented: the number of a vector was charged as four bytes and stored
/// as a whole document value.
#[test]
fn a_stored_copy_takes_what_was_told_before_it_was_made() {
    let text = |text: &str| Value::String(text.into());
    let nested = [
        Value::Null,
        Value::Bool(true),
        Value::Int(1),
        Value::Float(0.5),
        Value::Timestamp(7),
        text(""),
        text("body"),
        Value::Vector(vec![0.5; 9]),
        Value::Blob(vec![1; 5]),
        Value::Binary(vec![1; 6]),
        Value::Array(vec![text("a"), Value::Array(vec![]), Value::Int(1)]),
        Value::Map([("k".to_owned(), text("v"))].into()),
        Value::Map([].into()),
        Value::Geo(GeoValue::Point { lat: 1.0, lon: 2.0 }),
        Value::Document(rmpv::Value::Array(vec![rmpv::Value::from("d")])),
        Value::MultiVector(vec![vec![0.5; 3]; 2]),
        path_over(None),
        path_over(Some(text("id"))),
    ];
    for value in &nested {
        // Outside a map the value is stored as it is.
        assert_eq!(&value.clone().map_to_document(), &value.stored_copy());
        let map = Value::Map([("name".to_owned(), value.clone())].into());
        let stored = map.stored_copy();
        assert_eq!(stored, map.clone().map_to_document(), "{value:?}");
        let held = stored.held_bytes() - core::mem::size_of::<Value>() as u64;
        assert_eq!(map.stored_copy_bytes(), held, "{value:?}");
        assert!(
            matches!(&stored, Value::Document(rmpv::Value::Map(entries))
                if entries.capacity() == entries.len()),
            "{stored:?}"
        );
    }
}

/// Exact deduplication buckets by `hash_equal` and then compares: equal
/// values hashing apart would keep both copies of one value. Signed zeros
/// are equal, so they must hash alike, inside lists, maps and vectors too.
#[test]
fn equal_values_hash_equal() {
    let pairs = [
        (Value::Float(0.0), Value::Float(-0.0)),
        (
            Value::Vector(vec![0.0, 1.5]),
            Value::Vector(vec![-0.0, 1.5]),
        ),
        (
            Value::Array(vec![Value::Float(-0.0), Value::String("a".into())]),
            Value::Array(vec![Value::Float(0.0), Value::String("a".into())]),
        ),
        (
            Value::Map([("k".to_string(), Value::Float(-0.0))].into()),
            Value::Map([("k".to_string(), Value::Float(0.0))].into()),
        ),
        (
            Value::MultiVector(vec![vec![-0.0]]),
            Value::MultiVector(vec![vec![0.0]]),
        ),
        (
            Value::Geo(GeoValue::Point {
                lat: -0.0,
                lon: 2.0,
            }),
            Value::Geo(GeoValue::Point { lat: 0.0, lon: 2.0 }),
        ),
        (
            Value::Document(rmpv::Value::Map(vec![(
                rmpv::Value::from("k"),
                rmpv::Value::Array(vec![rmpv::Value::F64(-0.0), rmpv::Value::from(7)]),
            )])),
            Value::Document(rmpv::Value::Map(vec![(
                rmpv::Value::from("k"),
                rmpv::Value::Array(vec![rmpv::Value::F64(0.0), rmpv::Value::from(7)]),
            )])),
        ),
        (path_over(None), path_over(None)),
        (
            path_over(Some(Value::Float(0.0))),
            path_over(Some(Value::Float(-0.0))),
        ),
    ];
    for (a, b) in &pairs {
        assert_eq!(a, b);
        assert_eq!(equal_hash(a), equal_hash(b), "{a:?} and {b:?}");
    }
    // Kinds hash apart even where the payload bits coincide.
    assert_ne!(equal_hash(&Value::Int(5)), equal_hash(&Value::Timestamp(5)));
    assert_ne!(
        equal_hash(&Value::String("a".into())),
        equal_hash(&Value::String("b".into()))
    );
    // Content-bearing kinds hash by content, not only by kind: different
    // documents, points and paths do not all share one bucket.
    assert_ne!(
        equal_hash(&Value::Document(rmpv::Value::from(1))),
        equal_hash(&Value::Document(rmpv::Value::from(2)))
    );
    assert_ne!(
        equal_hash(&Value::Geo(GeoValue::Point { lat: 1.0, lon: 2.0 })),
        equal_hash(&Value::Geo(GeoValue::Point { lat: 2.0, lon: 1.0 }))
    );
    assert_ne!(
        equal_hash(&Value::Path(PathValue {
            nodes: vec![1],
            rels: vec![]
        })),
        equal_hash(&Value::Path(PathValue {
            nodes: vec![2],
            rels: vec![]
        }))
    );
}

/// The equality a query counts is `==` itself for every pair of values, kinds
/// apart, the order of a document's fields, signed zeros and NaN among them:
/// values that hash alike must be told apart by it exactly as before.
#[test]
fn counted_equality_answers_as_equality() {
    let doc = |fields: &[(&str, rmpv::Value)]| {
        let named = fields
            .iter()
            .map(|(name, value)| ((*name).into(), value.clone()));
        Value::Document(rmpv::Value::Map(named.collect()))
    };
    let entry = |key: &str, value: Value| Value::Map([(key.to_owned(), value)].into());
    let path = |nodes: &[u64], edge_type: &str| {
        Value::Path(PathValue {
            nodes: nodes.to_vec(),
            rels: vec![PathRel {
                edge_type: edge_type.into(),
                source: 1,
                target: 2,
                discriminator: None,
            }],
        })
    };
    let values = [
        Value::Null,
        Value::Bool(true),
        Value::Int(1),
        Value::Timestamp(1),
        Value::Float(1.0),
        Value::Float(0.0),
        Value::Float(-0.0),
        Value::Float(f64::NAN),
        Value::String("1".into()),
        Value::Blob(vec![1]),
        Value::Binary(vec![1]),
        Value::Geo(GeoValue::Point { lat: 1.0, lon: 2.0 }),
        Value::Vector(vec![1.0, 0.0]),
        Value::Vector(vec![1.0, -0.0]),
        Value::Vector(vec![1.0]),
        Value::Vector(vec![f32::NAN]),
        Value::MultiVector(vec![vec![1.0], vec![2.0]]),
        Value::MultiVector(vec![vec![1.0], vec![3.0]]),
        Value::MultiVector(vec![vec![1.0]]),
        Value::Array(vec![]),
        Value::Array(vec![Value::Int(1)]),
        Value::Array(vec![Value::Float(1.0)]),
        Value::Array(vec![Value::Int(1), Value::Int(2)]),
        Value::Array(vec![Value::Float(f64::NAN)]),
        entry("a", Value::Int(1)),
        entry("b", Value::Int(1)),
        entry("a", Value::Int(2)),
        doc(&[("a", 1.into())]),
        doc(&[("a", 1.into()), ("b", 2.into())]),
        doc(&[("b", 2.into()), ("a", 1.into())]),
        doc(&[("a", rmpv::Value::F64(1.0))]),
        doc(&[("a", rmpv::Value::Array(vec![1.into(), 2.into()]))]),
        doc(&[("a", rmpv::Value::Array(vec![1.into(), 3.into()]))]),
        Value::Document(rmpv::Value::Nil),
        Value::Document(rmpv::Value::Ext(1, vec![1])),
        path(&[1, 2], "R"),
        path(&[1, 3], "R"),
        path(&[1, 2], "S"),
        path_over(Some(Value::Int(1))),
        path_over(Some(Value::Float(f64::NAN))),
    ];
    for a in &values {
        for b in &values {
            assert_eq!(
                a.equals_metered(b, &mut Unmetered),
                Ok(a == b),
                "{a:?} and {b:?}"
            );
            if a == b {
                assert_eq!(equal_hash(a), equal_hash(b), "{a:?} and {b:?}");
            }
        }
    }
}

/// Stops the loop it counts for once more than `left` units are done, and
/// keeps the most it was given at once.
struct StopsAfter {
    left: u64,
    most: u64,
}

impl Meter for StopsAfter {
    type Stop = ();

    fn work(&mut self, units: u64) -> Result<(), ()> {
        self.most = self.most.max(units);
        self.left = self.left.checked_sub(units).ok_or(())?;
        Ok(())
    }

    fn scratch(&mut self, _bytes: u64) -> Result<(), ()> {
        Ok(())
    }
}

/// Hashing, comparing and sizing a value that is long in one kind of thing
/// only is counted a batch at a time at most, so it is stopped in the middle
/// of it. Bug prevented: a vector was counted whole before it was gone over,
/// and rows without a number in them were not counted at all.
#[test]
fn a_long_value_is_stopped_in_the_middle_of_it() {
    use crate::budget::CHECK_EVERY;
    const LONG: usize = 8 * CHECK_EVERY as usize;
    let path = Value::Path(PathValue {
        nodes: vec![1; LONG],
        rels: vec![],
    });
    let empty_rows = Value::MultiVector(vec![vec![]; LONG]);
    let long = [
        Value::Vector(vec![0.5; LONG]),
        Value::MultiVector(vec![vec![0.5; LONG]]),
        empty_rows.clone(),
        path,
    ];
    let hashed = |value: &Value, meter: &mut StopsAfter| {
        value.hash_equal(&mut rustc_hash::FxHasher::default(), meter)
    };
    let compared = |value: &Value, meter: &mut StopsAfter| {
        value.equals_metered(&value.clone(), meter).map(|same| {
            assert!(same);
        })
    };
    let sized = |value: &Value, meter: &mut StopsAfter| value.rmpv_bytes_metered(meter).map(drop);
    type Loop<'l> = &'l dyn Fn(&Value, &mut StopsAfter) -> Result<(), ()>;
    let loops = long
        .iter()
        .flat_map(|value| [(value, &hashed as Loop<'_>), (value, &compared as Loop<'_>)])
        // Its size is told of a list of numbers at once, and of each row.
        .chain([(&empty_rows, &sized as Loop<'_>)]);
    for (at, (value, run)) in loops.enumerate() {
        let meter = |left| StopsAfter { left, most: 0 };
        let mut whole = meter(u64::MAX);
        assert_eq!(run(value, &mut whole), Ok(()), "{at}");
        assert!(u64::MAX - whole.left >= LONG as u64, "{at}: not counted");
        assert!(whole.most <= CHECK_EVERY, "{at}: {} at once", whole.most);
        assert_eq!(run(value, &mut meter(LONG as u64 / 2)), Err(()), "{at}");
    }
}

/// What a value holds grows with what it allocated, through nesting: a
/// budget charging a scalar's size for a long string or a deep document
/// would let a query keep far more than its limit.
#[test]
fn held_bytes_counts_what_a_value_allocated() {
    let inline = core::mem::size_of::<Value>() as u64;
    assert_eq!(Value::Int(7).held_bytes(), inline);
    let text = "x".repeat(10_000);
    assert!(Value::String(text.clone()).held_bytes() >= inline + 10_000);
    let nested = Value::Array(vec![Value::String(text.clone()); 3]);
    assert!(nested.held_bytes() >= 3 * (inline + 10_000));
    let map = Value::Map([("k".to_string(), Value::String(text))].into());
    assert!(map.held_bytes() >= inline + 10_000);
    let doc = Value::Document(rmpv::Value::Array(vec![
        rmpv::Value::Binary(vec![0; 5_000]);
        2
    ]));
    assert!(doc.held_bytes() >= 10_000);
    assert!(Value::Vector(vec![0.0; 1_000]).held_bytes() >= inline + 4_000);
}

/// A copy is charged before it is made, so what it is said to take is what it
/// then holds, for every kind of value and however much room the original has
/// to spare: the original holds more by exactly that room. Told too little,
/// a budget would let the copy pass its limit; told too much, it would refuse
/// one that fits.
#[test]
fn copied_bytes_is_what_the_copy_holds() {
    const SPARE: usize = 1_000;
    fn roomy<T>(items: impl IntoIterator<Item = T>) -> Vec<T> {
        let mut roomy = Vec::with_capacity(SPARE);
        roomy.extend(items);
        roomy
    }
    let text = |s: &str| {
        let mut text = String::with_capacity(SPARE);
        text.push_str(s);
        text
    };
    let slot = core::mem::size_of::<Value>();
    let place = core::mem::size_of::<rmpv::Value>();
    let path = Value::Path(PathValue {
        nodes: roomy([1, 2]),
        rels: roomy([PathRel {
            edge_type: text("KNOWS"),
            source: 1,
            target: 2,
            discriminator: Some(Value::String(text("d"))),
        }]),
    });
    let path_spare = (SPARE - 2) * core::mem::size_of::<u64>()
        + (SPARE - 1) * core::mem::size_of::<PathRel>()
        + (SPARE - 5)
        + (SPARE - 1);
    for (value, spare) in [
        (Value::Null, 0),
        (Value::Int(7), 0),
        (Value::String(text("abc")), SPARE - 3),
        (Value::Binary(roomy([0, 1])), SPARE - 2),
        (Value::Vector(roomy([0.5; 3])), (SPARE - 3) * 4),
        (
            Value::MultiVector(vec![roomy([0.5; 2]), vec![0.5; 2]]),
            (SPARE - 2) * 4,
        ),
        (
            Value::Array(roomy([Value::String(text("abc")), Value::Null])),
            (SPARE - 2) * slot + (SPARE - 3),
        ),
        (
            Value::Map([(text("key"), Value::String(text("abc")))].into()),
            2 * (SPARE - 3),
        ),
        (
            Value::Document(rmpv::Value::Array(vec![
                rmpv::Value::Binary(roomy([0; 5])),
                rmpv::Value::from("abc"),
            ])),
            SPARE - 5,
        ),
        (
            Value::Document(rmpv::Value::Array(roomy([
                rmpv::Value::from(1),
                rmpv::Value::Map(roomy([("k".into(), 1.into())])),
            ]))),
            (SPARE - 2) * place + (SPARE - 1) * 2 * place,
        ),
        (path, path_spare),
    ] {
        let copy = value.clone();
        assert_eq!(copy, value);
        assert_eq!(
            slot as u64 + value.copied_bytes(),
            copy.held_bytes(),
            "{}",
            value.type_name()
        );
        assert_eq!(
            value.held_bytes() - copy.held_bytes(),
            spare as u64,
            "{}",
            value.type_name()
        );
    }
}

#[test]
fn type_names() {
    assert_eq!(Value::Null.type_name(), "NULL");
    assert_eq!(Value::Bool(true).type_name(), "BOOL");
    assert_eq!(Value::Int(42).type_name(), "INT");
    assert_eq!(Value::Float(2.72).type_name(), "FLOAT");
    assert_eq!(Value::String("hi".into()).type_name(), "STRING");
    assert_eq!(Value::Timestamp(1000000).type_name(), "TIMESTAMP");
    assert_eq!(Value::Vector(vec![1.0, 2.0]).type_name(), "VECTOR");
    assert_eq!(Value::Blob(vec![]).type_name(), "BLOB");
    assert_eq!(Value::Array(vec![]).type_name(), "ARRAY");
    assert_eq!(Value::Map(BTreeMap::new()).type_name(), "MAP");
    assert_eq!(
        Value::Geo(GeoValue::Point { lat: 0.0, lon: 0.0 }).type_name(),
        "GEO"
    );
    assert_eq!(Value::Binary(vec![]).type_name(), "BINARY");
    assert_eq!(
        Value::MultiVector(vec![vec![0.0], vec![1.0]]).type_name(),
        "MULTIVECTOR"
    );
}

#[test]
fn multi_vector_rejects_mixed_dim() {
    assert!(Value::try_multi_vector(vec![vec![0.0, 1.0], vec![2.0]]).is_none());
    assert!(Value::try_multi_vector(vec![]).is_none());
    assert!(Value::try_multi_vector(vec![vec![]]).is_none());
    let ok = Value::try_multi_vector(vec![vec![0.0, 1.0], vec![2.0, 3.0]]);
    assert!(matches!(ok, Some(Value::MultiVector(_))));
}

#[test]
fn multi_vector_to_rmpv_shape() {
    let mv = Value::MultiVector(vec![vec![0.5, 1.5], vec![2.5, 3.5]]);
    let rmp = mv.to_rmpv();
    let rmpv::Value::Array(outer) = rmp else {
        unreachable!("MultiVector::to_rmpv must produce outer Array");
    };
    assert_eq!(outer.len(), 2);
    for row in &outer {
        let rmpv::Value::Array(inner) = row else {
            unreachable!("MultiVector::to_rmpv must produce inner Array");
        };
        assert_eq!(inner.len(), 2);
    }
}

#[test]
fn multi_vector_accessor() {
    let mv = Value::MultiVector(vec![vec![1.0, 2.0]]);
    assert_eq!(mv.as_multi_vector().map(|r| r.len()), Some(1));
    assert_eq!(Value::Int(1).as_multi_vector(), None);
}

#[test]
fn is_null() {
    assert!(Value::Null.is_null());
    assert!(!Value::Int(0).is_null());
}

#[test]
fn accessor_methods() {
    assert_eq!(Value::Int(42).as_int(), Some(42));
    assert_eq!(Value::Float(2.72).as_float(), Some(2.72));
    assert_eq!(Value::String("hi".into()).as_str(), Some("hi"));
    assert_eq!(Value::Bool(true).as_bool(), Some(true));
    assert_eq!(
        Value::Vector(vec![1.0, 2.0]).as_vector(),
        Some([1.0f32, 2.0].as_slice())
    );
    assert_eq!(
        Value::Timestamp(1234567890).as_timestamp(),
        Some(1234567890)
    );

    // Wrong type returns None
    assert_eq!(Value::String("hi".into()).as_int(), None);
    assert_eq!(Value::Int(42).as_str(), None);
}

#[test]
fn msgpack_roundtrip_all_types() {
    let values = vec![
        Value::Null,
        Value::Bool(false),
        Value::Int(i64::MAX),
        Value::Float(f64::MIN),
        Value::String("hello world".into()),
        Value::Timestamp(1_700_000_000_000_000),
        Value::Vector(vec![0.1, 0.2, 0.3, 0.4]),
        Value::Blob(vec![0xCA, 0xFE, 0xBA, 0xBE]),
        Value::Array(vec![Value::Int(1), Value::String("two".into())]),
        Value::Map({
            let mut m = BTreeMap::new();
            m.insert("key".into(), Value::Int(42));
            m
        }),
        Value::Geo(GeoValue::Point {
            lat: 48.8566,
            lon: 2.3522,
        }),
        Value::Binary(vec![0xFF, 0x00]),
        Value::Document(rmpv::Value::Map(vec![(
            rmpv::Value::String("nested".into()),
            rmpv::Value::Map(vec![(
                rmpv::Value::String("key".into()),
                rmpv::Value::Integer(42.into()),
            )]),
        )])),
        Value::MultiVector(vec![
            vec![0.1, 0.2, 0.3],
            vec![0.4, 0.5, 0.6],
            vec![0.7, 0.8, 0.9],
        ]),
    ];

    for val in &values {
        let bytes = rmp_serde::to_vec(val).expect("serialize");
        let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(val, &restored, "roundtrip failed for {}", val.type_name());
    }
}

#[test]
fn vector_metric_roundtrip() {
    let metrics = vec![
        VectorMetric::Cosine,
        VectorMetric::L2,
        VectorMetric::DotProduct,
        VectorMetric::L1,
    ];
    for m in &metrics {
        let bytes = rmp_serde::to_vec(m).expect("serialize");
        let restored: VectorMetric = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(m, &restored);
    }
}

#[test]
fn geo_point_roundtrip() {
    let geo = GeoValue::Point {
        lat: 55.7558,
        lon: 37.6173,
    };
    let bytes = rmp_serde::to_vec(&geo).expect("serialize");
    let restored: GeoValue = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(geo, restored);
}

#[test]
fn nested_array() {
    let val = Value::Array(vec![
        Value::Array(vec![Value::Int(1), Value::Int(2)]),
        Value::String("flat".into()),
    ]);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn nested_map() {
    let mut inner = BTreeMap::new();
    inner.insert("nested".into(), Value::Bool(true));
    let mut outer = BTreeMap::new();
    outer.insert("child".into(), Value::Map(inner));
    outer.insert("name".into(), Value::String("test".into()));

    let val = Value::Map(outer);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn large_vector() {
    let vec = vec![0.5f32; 384]; // typical embedding size
    let val = Value::Vector(vec);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn empty_values() {
    let empties = vec![
        Value::String(String::new()),
        Value::Vector(vec![]),
        Value::Blob(vec![]),
        Value::Array(vec![]),
        Value::Map(BTreeMap::new()),
        Value::Binary(vec![]),
    ];
    for val in &empties {
        let bytes = rmp_serde::to_vec(val).expect("serialize");
        let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(val, &restored);
    }
}

#[test]
fn document_type_name() {
    let doc = Value::Document(rmpv::Value::Map(vec![]));
    assert_eq!(doc.type_name(), "DOCUMENT");
}

#[test]
fn document_null_is_null() {
    let doc = Value::Document(rmpv::Value::Nil);
    assert!(!doc.is_null()); // Document(Nil) is NOT Value::Null
}

#[test]
fn document_accessor() {
    let inner = rmpv::Value::String("hello".into());
    let doc = Value::Document(inner.clone());
    assert_eq!(doc.as_document(), Some(&inner));
    assert_eq!(Value::Int(42).as_document(), None);
}

#[test]
fn document_roundtrip_nested_5_levels() {
    // Build 5-level nested document: {a: {b: {c: {d: {e: "deep"}}}}}
    let level5 = rmpv::Value::Map(vec![(
        rmpv::Value::String("e".into()),
        rmpv::Value::String("deep".into()),
    )]);
    let level4 = rmpv::Value::Map(vec![(rmpv::Value::String("d".into()), level5)]);
    let level3 = rmpv::Value::Map(vec![(rmpv::Value::String("c".into()), level4)]);
    let level2 = rmpv::Value::Map(vec![(rmpv::Value::String("b".into()), level3)]);
    let level1 = rmpv::Value::Map(vec![(rmpv::Value::String("a".into()), level2)]);

    let val = Value::Document(level1);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_heterogeneous_array() {
    // Document can contain heterogeneous arrays (unlike Value::Array which is homogeneous)
    let doc = rmpv::Value::Map(vec![(
        rmpv::Value::String("mixed".into()),
        rmpv::Value::Array(vec![
            rmpv::Value::Integer(42.into()),
            rmpv::Value::String("hello".into()),
            rmpv::Value::Boolean(true),
            rmpv::Value::Nil,
            rmpv::Value::F64(9.81),
            rmpv::Value::Array(vec![rmpv::Value::Integer(1.into())]),
        ]),
    )]);
    let val = Value::Document(doc);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_empty_map() {
    let val = Value::Document(rmpv::Value::Map(vec![]));
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_serialized_size() {
    let small = Value::Document(rmpv::Value::Map(vec![(
        rmpv::Value::String("key".into()),
        rmpv::Value::String("val".into()),
    )]));
    let size = small.document_serialized_size();
    assert!(size.is_some());
    assert!(size.expect("size") > 0);
    assert!(size.expect("size") < 100);

    // Non-document returns None
    assert!(Value::Int(42).document_serialized_size().is_none());
}

#[test]
fn document_complex_realistic() {
    // Realistic IoT device config document
    let config = rmpv::Value::Map(vec![
        (
            rmpv::Value::String("device_id".into()),
            rmpv::Value::String("sensor-001".into()),
        ),
        (
            rmpv::Value::String("firmware".into()),
            rmpv::Value::String("2.1.3".into()),
        ),
        (
            rmpv::Value::String("enabled".into()),
            rmpv::Value::Boolean(true),
        ),
        (
            rmpv::Value::String("sample_rate_hz".into()),
            rmpv::Value::Integer(100.into()),
        ),
        (
            rmpv::Value::String("thresholds".into()),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::String("temp_min".into()),
                    rmpv::Value::F64(-40.0),
                ),
                (
                    rmpv::Value::String("temp_max".into()),
                    rmpv::Value::F64(85.0),
                ),
                (
                    rmpv::Value::String("humidity_max".into()),
                    rmpv::Value::F64(95.0),
                ),
            ]),
        ),
        (
            rmpv::Value::String("tags".into()),
            rmpv::Value::Array(vec![
                rmpv::Value::String("production".into()),
                rmpv::Value::String("outdoor".into()),
            ]),
        ),
        (
            rmpv::Value::String("calibration".into()),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::String("last_date".into()),
                    rmpv::Value::String("2026-01-15".into()),
                ),
                (
                    rmpv::Value::String("offsets".into()),
                    rmpv::Value::Array(vec![
                        rmpv::Value::F64(0.01),
                        rmpv::Value::F64(-0.03),
                        rmpv::Value::F64(0.005),
                    ]),
                ),
            ]),
        ),
    ]);
    let val = Value::Document(config);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn vector_consistency_mode_default_is_current() {
    assert_eq!(
        VectorConsistencyMode::default(),
        VectorConsistencyMode::Current
    );
}

#[test]
fn vector_consistency_mode_from_str() {
    assert_eq!(
        VectorConsistencyMode::from_str_opt("current"),
        Some(VectorConsistencyMode::Current)
    );
    assert_eq!(
        VectorConsistencyMode::from_str_opt("SNAPSHOT"),
        Some(VectorConsistencyMode::Snapshot)
    );
    assert_eq!(
        VectorConsistencyMode::from_str_opt("Exact"),
        Some(VectorConsistencyMode::Exact)
    );
    assert_eq!(VectorConsistencyMode::from_str_opt("invalid"), None);
    assert_eq!(VectorConsistencyMode::from_str_opt(""), None);
}

#[test]
fn vector_consistency_mode_as_str() {
    assert_eq!(VectorConsistencyMode::Current.as_str(), "current");
    assert_eq!(VectorConsistencyMode::Snapshot.as_str(), "snapshot");
    assert_eq!(VectorConsistencyMode::Exact.as_str(), "exact");
}

#[test]
fn vector_mvcc_stats_default() {
    let stats = VectorMvccStats::default();
    assert_eq!(stats.candidates_fetched, 0);
    assert_eq!(stats.candidates_visible, 0);
    assert_eq!(stats.candidates_filtered, 0);
    assert_eq!(stats.expansion_rounds, 0);
    assert!((stats.overfetch_factor - 0.0).abs() < f64::EPSILON);
}

/// A value given up for a document is the one a copy of it would be, a text,
/// a binary or a document moved there and not copied, and what the rest
/// takes is told before.
#[test]
fn a_value_given_up_becomes_the_same_document() {
    let text = "a text of its own".to_owned();
    let at = text.as_ptr();
    let moved = Value::String(text).into_rmpv();
    assert_eq!(moved.as_str().map(str::as_ptr), Some(at));

    let kept = [
        Value::String("text".into()),
        Value::Blob(vec![1; 5]),
        Value::Binary(vec![1; 6]),
        Value::Document(rmpv::Value::Array(vec![rmpv::Value::from("d")])),
        Value::Null,
        Value::Int(1),
    ];
    let made = [
        Value::Vector(vec![0.5; 9]),
        Value::Array(vec![Value::String("a".into()), Value::Int(1)]),
        Value::Map([("k".to_owned(), Value::String("v".into()))].into()),
        Value::Geo(GeoValue::Point { lat: 1.0, lon: 2.0 }),
    ];
    for value in kept.iter().chain(&made) {
        assert_eq!(value.clone().into_rmpv(), value.to_rmpv(), "{value:?}");
    }
    for value in &kept {
        assert_eq!(value.into_rmpv_bytes(), 0, "{value:?}");
    }
    let slot = core::mem::size_of::<rmpv::Value>() as u64;
    for value in &made {
        assert_eq!(
            value.into_rmpv_bytes(),
            value.rmpv_bytes() - slot,
            "{value:?}"
        );
    }
}
