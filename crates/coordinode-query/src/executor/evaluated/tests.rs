use super::*;
use coordinode_core::budget::{CHECK_EVERY, CancelFlag, TransferRefused};
use std::cell::RefCell;

const AMPLE: u64 = 1 << 30;
const TEXT: usize = 4096;

fn text(fill: char) -> Value {
    Value::String(core::iter::repeat_n(fill, TEXT).collect())
}

fn list(items: impl IntoIterator<Item = Value>) -> Value {
    Value::Array(items.into_iter().collect())
}

/// What `made` allocates is exactly what its charge pays for.
#[track_caller]
fn paid_exactly(made: &Evaluated<'_, '_>) {
    let Evaluated::Owned { value, charge } = made else {
        panic!("borrowed: {made:?}");
    };
    assert_eq!(charge.bytes(), allocated(value), "{value:?}");
}

/// Reading a value costs nothing, a copy of it is charged, and the charge
/// goes back with it. A copy past the limit is refused before it is made.
#[test]
fn only_a_copy_is_charged() {
    let budget = QueryBudget::new(TEXT as u64);
    let held = text('a');
    let read = Evaluated::read(Some(&held));
    assert_eq!(budget.memory_used(), 0);
    assert_eq!(read.as_value(), &held);

    let copy = Evaluated::copy_of(&held, &budget).unwrap();
    paid_exactly(&copy);
    assert_eq!(budget.memory_used(), TEXT as u64);
    assert!(matches!(
        Evaluated::copy_of(&held, &budget),
        Err(BudgetStop::Memory { .. })
    ));
    drop(copy);
    assert_eq!(budget.memory_used(), 0);
}

/// A made value moves into its keeper with its charge: a budget with room for
/// one of it is enough. A borrowed one is copied, and needs room of its own.
#[test]
fn a_made_value_is_paid_once_however_often_it_moves() {
    let budget = QueryBudget::new(TEXT as u64 + TEXT as u64 / 2);
    let source = text('a');
    let made = Evaluated::copy_of(&source, &budget).unwrap();
    let mut kept = budget.empty_charge();
    let value = made.into_value(&mut kept).unwrap();
    assert_eq!(value, source);
    assert_eq!(kept.bytes(), TEXT as u64);
    assert_eq!(budget.memory_peak(), TEXT as u64);

    let refused = Evaluated::Borrowed(&value).into_value(&mut kept);
    assert!(matches!(
        refused,
        Err(EvalError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(kept.bytes(), TEXT as u64, "a refusal charges nothing");
}

/// A value charged on one budget is not handed to a keeper on another.
#[test]
fn a_made_value_stays_on_its_budget() {
    let (budget, other) = (QueryBudget::new(AMPLE), QueryBudget::new(AMPLE));
    let made = Evaluated::copy_of(&text('a'), &budget).unwrap();
    let mut kept = other.empty_charge();
    assert!(matches!(
        made.into_value(&mut kept),
        Err(EvalError::ChargeTransfer(TransferRefused::OtherBudget))
    ));
    assert_eq!((kept.bytes(), other.memory_used()), (0, 0));
}

/// An element leaves a made list with its own share of the charge, and a
/// place already taken, or none at all, reads as NULL.
#[test]
fn an_element_moves_out_with_its_share() {
    let budget = QueryBudget::new(AMPLE);
    let mut made = Evaluated::copy_of(&list([text('a'), Value::Int(1)]), &budget).unwrap();
    let whole = budget.memory_used();
    let mut work = BatchedWork::new(&budget);
    let first = made.take_element(0, &mut work).unwrap();
    assert_eq!(first.as_value(), &text('a'));
    paid_exactly(&first);
    paid_exactly(&made);
    assert_eq!(budget.memory_used(), whole, "nothing charged anew");
    for at in [0, 2] {
        let none = made.take_element(at, &mut work).unwrap();
        assert_eq!(none.as_value(), &Value::Null, "{at}");
    }
    drop(made);
    assert_eq!(budget.memory_used(), TEXT as u64);

    let held = list([text('b')]);
    let mut read = Evaluated::Borrowed(&held);
    let taken = read.take_element(0, &mut work);
    assert!(matches!(taken, Ok(Evaluated::Borrowed(_))));
    assert_eq!(held, list([text('b')]), "a borrowed list keeps its own");
    let mut number = Evaluated::Borrowed(&Value::Int(1));
    let none = number.take_element(0, &mut work).unwrap();
    assert_eq!(none.as_value(), &Value::Null);
}

/// An element of a list inside a document leaves a made one with its share,
/// whatever it is, and is a copy of another; the list pays for what it still
/// holds, the place of the element with it. Joined to a list, they are its
/// elements.
#[test]
fn an_element_moves_out_of_a_document() {
    let budget = QueryBudget::new(AMPLE);
    let items = vec![
        "a".repeat(TEXT).into(),
        rmpv::Value::Array(vec!["b".repeat(TEXT).into(), 1.into()]),
        rmpv::Value::Map(vec![("k".into(), "c".repeat(TEXT).into())]),
        rmpv::Value::Binary(vec![7; TEXT]),
        5.into(),
    ];
    let expected = [
        text('a'),
        Value::Document(items[1].clone()),
        Value::Document(items[2].clone()),
        Value::Binary(vec![7; TEXT]),
        Value::Int(5),
    ];
    let source = Value::Document(rmpv::Value::Array(items));
    let of = |made| match made {
        true => Evaluated::copy_of(&source, &budget).unwrap(),
        false => Evaluated::Borrowed(&source),
    };
    let mut work = BatchedWork::new(&budget);
    for made in [false, true] {
        let mut taken = of(made);
        for (at, expected) in expected.iter().enumerate() {
            let element = taken.take_element(at, &mut work).unwrap();
            assert_eq!(element.as_value(), expected, "{at}, made {made}");
            paid_exactly(&element);
            if made {
                paid_exactly(&taken);
            }
        }
        let none = taken.take_element(expected.len(), &mut work).unwrap();
        assert_eq!(none.as_value(), &Value::Null);
        drop(taken);

        let mut joined = ListBuilder::with_slots(expected.len() + 1, &budget).unwrap();
        joined.append(of(made)).unwrap();
        joined.append(Evaluated::Borrowed(&Value::Int(6))).unwrap();
        let joined = joined.finish();
        paid_exactly(&joined);
        let whole = list(expected.iter().cloned().chain([Value::Int(6)]));
        assert_eq!(joined.as_value(), &whole, "made {made}");
    }
    assert_eq!(budget.memory_used(), 0);
}

/// An entry of a made map takes its share with it and the rest returns; a
/// document's stays where it is until it is kept; what has no such entry
/// reads as NULL.
#[test]
fn an_entry_keeps_only_its_own_share() {
    let budget = QueryBudget::new(AMPLE);
    let map = Value::Map([("a".into(), text('a')), ("b".into(), text('b'))].into());
    let made = Placed::Value(Evaluated::copy_of(&map, &budget).unwrap());
    let entry = made.entry("a").unwrap().evaluated(&budget).unwrap();
    assert_eq!(entry.as_value(), &text('a'));
    paid_exactly(&entry);
    assert_eq!(budget.memory_used(), TEXT as u64);
    drop(entry);

    let read = |value| Placed::Value(Evaluated::Borrowed(value));
    assert!(matches!(
        read(&map).entry("a"),
        Ok(Placed::Value(Evaluated::Borrowed(_)))
    ));
    let document = Value::Document(rmpv::Value::Map(vec![("k".into(), "v".into())]));
    let found = read(&document).entry("k").unwrap();
    assert!(matches!(found, Placed::Document(_)));
    assert_eq!(budget.memory_used(), 0, "nothing is copied to be found");
    let kept = found.evaluated(&budget).unwrap();
    assert_eq!(kept.as_value(), &Value::String("v".into()));
    paid_exactly(&kept);
    for (value, key) in [(&map, "c"), (&document, "c"), (&Value::Int(1), "a")] {
        let missing = read(value).entry(key).unwrap().evaluated(&budget).unwrap();
        assert_eq!(missing.as_value(), &Value::Null, "{value:?}");
    }
}

/// A part of a made document moves out with its share, whatever it is, and is
/// what reading it where it stands gives. Bytes that are no text are kept as
/// they are either way, and have no size.
#[test]
fn a_part_of_a_made_document_moves_out() {
    let budget = QueryBudget::new(AMPLE);
    // A string of one byte that is no text; through serde it would be binary.
    let not_text = rmpv::decode::read_value(&mut &[0xa1, 0xff][..]).unwrap();
    assert!(
        matches!(&not_text, rmpv::Value::String(text) if !text.is_str()),
        "{not_text:?}"
    );
    let document = Value::Document(rmpv::Value::Map(vec![
        ("text".into(), "v".repeat(TEXT).into()),
        ("binary".into(), rmpv::Value::Binary(vec![7; TEXT])),
        (
            "list".into(),
            rmpv::Value::Array(vec!["e".into(), 1.into()]),
        ),
        ("number".into(), 7.into()),
        ("large".into(), u64::MAX.into()),
        ("nil".into(), rmpv::Value::Nil),
        ("not_text".into(), not_text),
    ]));
    for key in [
        "text", "binary", "list", "number", "large", "nil", "not_text", "none",
    ] {
        let read = Placed::Value(Evaluated::Borrowed(&document));
        let read = read.entry(key).unwrap();
        let size = read.size();
        let read = read.evaluated(&budget).unwrap();
        let used = budget.memory_used();
        let made = Placed::Value(Evaluated::copy_of(&document, &budget).unwrap());
        let moved = made.entry(key).unwrap();
        assert_eq!(moved.size(), size, "{key}");
        let moved = moved.evaluated(&budget).unwrap();
        assert_eq!(budget.memory_used(), used * 2, "{key}: the rest returned");
        assert_eq!(moved.as_value(), read.as_value(), "{key}");
        if key != "none" {
            paid_exactly(&moved);
        }
        let expected = match key {
            "text" => Value::Int(TEXT as i64),
            "list" => Value::Int(2),
            _ => Value::Null,
        };
        assert_eq!(size, expected, "{key}");
        if key == "not_text" {
            assert!(matches!(read.as_value(), Value::Document(_)));
        }
    }
}

/// An element and a part of a list are the same whether the list is read where
/// it stands or was made, inside a document or not, and only what they hold is
/// paid for. What is no list has neither.
#[test]
fn a_part_of_a_list_is_the_same_wherever_the_list_is() {
    let budget = QueryBudget::new(AMPLE);
    let texts = ["a", "b", "c"].map(|text| text.repeat(TEXT));
    let plain = Value::Array(texts.iter().cloned().map(Value::String).collect());
    let inside = |texts: &[String]| {
        let items = texts.iter().map(|text| text.as_str().into()).collect();
        Value::Document(rmpv::Value::Array(items))
    };
    let document = inside(&texts);
    let part = Value::Array(texts[1..].iter().cloned().map(Value::String).collect());
    for (list, part, none) in [
        (&plain, part, Value::Array(Vec::new())),
        (&document, inside(&texts[1..]), inside(&[])),
    ] {
        for made in [false, true] {
            let of = || {
                Placed::Value(match made {
                    true => Evaluated::copy_of(list, &budget).unwrap(),
                    false => Evaluated::Borrowed(list),
                })
            };
            assert_eq!(of().list_len(), Some(3));
            for (index, expected) in [
                (Value::Int(0), Value::String(texts[0].clone())),
                (Value::Int(-1), Value::String(texts[2].clone())),
                (Value::Int(3), Value::Null),
                (Value::Int(-4), Value::Null),
                (Value::String("0".into()), Value::Null),
                (Value::Null, Value::Null),
            ] {
                let element = of().element(&index).unwrap().evaluated(&budget).unwrap();
                assert_eq!(element.as_value(), &expected, "[{index:?}] of {list:?}");
                assert!(budget.memory_used() <= TEXT as u64);
                if let Evaluated::Owned { .. } = element {
                    paid_exactly(&element);
                }
            }
            for ((from, to), expected) in [((1, 3), &part), ((2, 2), &none), ((0, 3), list)] {
                let part = of().slice(from, to, &budget).unwrap();
                assert_eq!(part.as_value(), expected, "[{from}..{to}]");
                if let Evaluated::Owned { .. } = part {
                    paid_exactly(&part);
                }
            }
            assert_eq!(budget.memory_used(), 0);
        }
    }
    let map = Value::Document(rmpv::Value::Map(vec![("k".into(), 1.into())]));
    for value in [&map, &Value::Int(1), &Value::Null] {
        let read = || Placed::Value(Evaluated::Borrowed(value));
        assert_eq!(read().list_len(), None, "{value:?}");
        let element = read().element(&Value::Int(0)).unwrap();
        assert_eq!(element.evaluated(&budget).unwrap().as_value(), &Value::Null);
    }
    let entry = Placed::Document(match &map {
        Value::Document(map) => map,
        other => panic!("{other:?}"),
    });
    let entry = entry.element(&Value::String("k".into())).unwrap();
    assert_eq!(entry.evaluated(&budget).unwrap().as_value(), &Value::Int(1));
}

/// A part of a list inside a document that there is no room for is refused
/// before it is copied, and nothing stays charged.
#[test]
fn a_part_there_is_no_room_for_is_not_copied() {
    let items = vec!["a".repeat(TEXT).into(), 1.into()];
    let document = Value::Document(rmpv::Value::Array(items));
    let budget = QueryBudget::new(TEXT as u64 / 2);
    let read = || Placed::Value(Evaluated::Borrowed(&document));
    let element = read().element(&Value::Int(0)).unwrap();
    assert!(matches!(
        element.evaluated(&budget),
        Err(BudgetStop::Memory { .. })
    ));
    assert!(matches!(
        read().slice(0, 1, &budget),
        Err(EvalError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!((budget.memory_used(), budget.memory_peak()), (0, 0));
    let small = read().slice(1, 2, &budget).unwrap();
    let expected = Value::Document(rmpv::Value::Array(vec![1.into()]));
    assert_eq!(small.as_value(), &expected);
}

/// Copying a large list or map, or adding one to a list, ends where the
/// statement is cancelled, before anything is charged or while the copy is
/// made, and holds nothing after. A list made is added without going over what
/// is in it, and a small one is copied without a step of the count the whole
/// statement shares. Bug prevented: a large value was measured and copied to
/// its end whatever became of the statement.
#[test]
fn a_large_copy_ends_where_the_statement_is_cancelled() {
    let numbers = || (0..VALUES as i64).map(Value::Int);
    let nested = list([list(numbers()), Value::Int(1)]);
    let named = numbers().map(|n| (format!("{n:?}"), n)).collect();
    let map = list([Value::Map(named)]);
    for way in ["kept", "made", "added"] {
        for source in [&nested, &map] {
            let copy = |cancelled_after: Option<u64>| {
                let (budget, flag) = watched();
                LEFT.set(cancelled_after.map(|looks| (looks, flag)));
                let mut kept = budget.empty_charge();
                let same = match way {
                    "kept" => Evaluated::Borrowed(source)
                        .into_value(&mut kept)
                        .map(|value| &value == source),
                    "made" => Evaluated::copy_of(source, &budget)
                        .map(|made| made.as_value() == source)
                        .map_err(EvalError::from),
                    _ => {
                        let mut joined = ListBuilder::with_slots(2, &budget).unwrap();
                        joined
                            .append(Evaluated::Borrowed(source))
                            .map(|()| joined.finish().as_value() == source)
                    }
                };
                LEFT.set(None);
                if same.is_err() {
                    assert_eq!(kept.bytes(), 0, "{way}: a refusal charges nothing");
                }
                drop(kept);
                assert_eq!(budget.memory_used(), 0, "{way}: nothing stays held");
                (same, budget.work_done() / CHECK_EVERY, budget.memory_peak())
            };
            // Ends no more than a few checks after it was cancelled at `looks`,
            // and gives the most it had charged.
            let ended_at = |looks: u64| {
                let (ended, checks, charged) = copy(Some(looks));
                assert!(
                    matches!(ended, Err(EvalError::Budget(BudgetStop::Cancelled))),
                    "{way}: {ended:?}"
                );
                assert!(
                    (looks..=looks + 3).contains(&checks),
                    "{way}: ended at check {checks}, cancelled at {looks}"
                );
                charged
            };
            // Before it is known how much there is to pay for,
            let charged = ended_at(8);
            assert!(charged < VALUES, "{way}: {charged} bytes charged");
            let (whole, checks, _) = copy(None);
            assert!(matches!(whole, Ok(true)), "{way}: {whole:?}");
            // and near the end of the copy, which was paid for before.
            let charged = ended_at(checks - 4);
            assert!(charged >= VALUES, "{way}: {charged} bytes charged");
        }
    }

    let budget = QueryBudget::new(AMPLE);
    let made = Evaluated::copy_of(&nested, &budget).unwrap();
    let done = budget.work_done();
    let mut joined = ListBuilder::with_slots(2, &budget).unwrap();
    joined.append(made).unwrap();
    assert_eq!(budget.work_done(), done, "what is moved is not gone over");
    let joined = joined.finish();
    paid_exactly(&joined);
    assert_eq!(joined.as_value(), &nested);
    drop(joined);
    assert_eq!(budget.memory_used(), 0);

    let budget = QueryBudget::new(AMPLE);
    let small = list([list([Value::Int(1), text('a')]), Value::Int(2)]);
    let mut kept = budget.empty_charge();
    let value = Evaluated::Borrowed(&small).into_value(&mut kept).unwrap();
    assert_eq!(value, small);
    let mut joined = ListBuilder::with_slots(2, &budget).unwrap();
    joined.append(Evaluated::Borrowed(&small)).unwrap();
    assert_eq!(joined.finish().as_value(), &small);
    assert_eq!(budget.work_done(), 0);
}

/// More values than a statement goes over between two checks, many times.
const VALUES: u64 = 16 * CHECK_EVERY;

thread_local! {
    /// The looks at the time left before the statement is cancelled.
    static LEFT: RefCell<Option<(u64, CancelFlag)>> = const { RefCell::new(None) };
}

/// Each check of the budget looks at the flag, then at the time.
fn look_at_the_time() -> u64 {
    LEFT.with_borrow_mut(|left| match left {
        Some((0, flag)) => flag.cancel(),
        Some((looks, _)) => *looks -= 1,
        None => {}
    });
    0
}

/// A budget [`LEFT`] can cancel, with the flag it does that by.
fn watched() -> (QueryBudget, CancelFlag) {
    let flag = CancelFlag::new();
    let budget = QueryBudget::new(AMPLE)
        .with_cancel(flag.clone())
        .with_deadline(1, look_at_the_time);
    (budget, flag)
}

/// Taking a large element or part of a list inside a document counts every value
/// it measures and every one it copies, so a statement cancelled meanwhile ends
/// inside either and holds nothing after. Bug prevented: one large value was
/// measured and copied to its end whatever became of the statement.
#[test]
fn a_large_part_ends_where_the_statement_is_cancelled() {
    let numbers = rmpv::Value::Array((0..VALUES).map(rmpv::Value::from).collect());
    let items = vec![1.into(), numbers.clone(), 2.into()];
    let document = Value::Document(rmpv::Value::Array(items));
    let element = Value::Document(numbers.clone());
    let part = Value::Document(rmpv::Value::Array(vec![numbers, 2.into()]));
    // What was made moves: it is measured, and not copied.
    for (made, sliced) in [(false, false), (false, true), (true, false), (true, true)] {
        let take = |cancelled_after: Option<u64>| {
            let (budget, flag) = watched();
            let list = Placed::Value(match made {
                true => Evaluated::copy_of(&document, &budget).unwrap(),
                false => Evaluated::Borrowed(&document),
            });
            let (before, done) = (budget.memory_peak(), budget.work_done());
            LEFT.set(cancelled_after.map(|looks| (looks, flag)));
            let taken = match sliced {
                true => list.slice(1, 3, &budget),
                false => list
                    .element(&Value::Int(1))
                    .and_then(|element| Ok(element.evaluated(&budget)?)),
            };
            LEFT.set(None);
            let taken = taken.map(|taken| {
                paid_exactly(&taken);
                taken.as_value() == if sliced { &part } else { &element }
            });
            assert_eq!(budget.memory_used(), 0, "nothing stays held");
            let work = budget.work_done() - done;
            (taken, work, budget.memory_peak() - before)
        };
        let case = format!("made {made}, sliced {sliced}");
        let (whole, work, _) = take(None);
        assert!(matches!(whole, Ok(true)), "{case}: {whole:?}");
        let passes = if made { 1 } else { 2 };
        assert!(work >= passes * VALUES, "{case}: {work} units of work");

        for pass in 0..passes {
            let looks = pass * 16 + 8;
            let (ended, work, taken) = take(Some(looks));
            assert!(
                matches!(ended, Err(EvalError::Budget(BudgetStop::Cancelled))),
                "{case}: {ended:?}"
            );
            let checks = work / CHECK_EVERY;
            assert!(
                (looks..=looks + 3).contains(&checks),
                "{case}: ended at check {checks}, cancelled at {looks}"
            );
            // Measured first, and charged before any of it is copied.
            if !made {
                assert_eq!(taken >= VALUES, pass == 1, "{case}: {taken} bytes charged");
            }
        }
    }
}

/// A slice holds its own elements only, and the whole list is itself.
#[test]
fn a_slice_pays_for_what_it_keeps() {
    let budget = QueryBudget::new(AMPLE);
    let source = list([text('a'), text('b'), text('c')]);
    let made = || Evaluated::copy_of(&source, &budget).unwrap();
    let part = made().slice(1, 2, &budget).unwrap();
    assert_eq!(part.as_value(), &list([text('b')]));
    paid_exactly(&part);
    assert_eq!(budget.memory_used(), TEXT as u64 + SLOT);
    drop(part);

    let none = made().slice(3, 3, &budget).unwrap();
    assert_eq!(none.as_value(), &list([]));
    assert_eq!(budget.memory_used(), 0);
    let whole = Evaluated::Borrowed(&source).slice(0, 3, &budget).unwrap();
    assert!(matches!(whole, Evaluated::Borrowed(_)), "nothing is copied");
}

/// A list is paid for slot by slot and element by element, whichever way the
/// elements come.
#[test]
fn a_built_list_is_paid_exactly() {
    let budget = QueryBudget::new(AMPLE);
    let mut grown = ListBuilder::new(&budget);
    for fill in ['a', 'b', 'c', 'd', 'e'] {
        grown.push(Evaluated::Borrowed(&text(fill))).unwrap();
    }
    let grown = grown.finish();
    paid_exactly(&grown);

    let mut joined = ListBuilder::with_slots(7, &budget).unwrap();
    let tail = list([Value::Int(1)]);
    joined.append(grown).unwrap();
    joined.append(Evaluated::Borrowed(&tail)).unwrap();
    joined.append(Evaluated::Borrowed(&Value::Int(2))).unwrap();
    let joined = joined.finish();
    paid_exactly(&joined);
    let Value::Array(items) = joined.as_value() else {
        panic!("{joined:?}");
    };
    assert_eq!(items.len(), 7);
    assert_eq!(items[5..], [Value::Int(1), Value::Int(2)]);
    drop(joined);
    assert_eq!(budget.memory_used(), 0);
}

/// Values another charge pays for are not charged again when kept, and that
/// charge must cover them on the same budget.
#[test]
fn a_moved_value_brings_what_pays_for_it() {
    let budget = QueryBudget::new(TEXT as u64 + 4 * SLOT);
    let mut paid = budget.reserve(TEXT as u64).unwrap();
    let mut moved = ListBuilder::with_slots(1, &budget).unwrap();
    let bytes = moved.push_moved(text('a')).unwrap();
    assert_eq!(bytes, TEXT as u64);
    let mut share = paid.empty_like();
    paid.transfer(bytes, &mut share).unwrap();
    let made = moved.finish_with(share).unwrap();
    paid_exactly(&made);

    let other = QueryBudget::new(AMPLE);
    let foreign = ListBuilder::new(&budget).finish_with(other.reserve(1).unwrap());
    assert!(matches!(
        foreign,
        Err(EvalError::ChargeTransfer(TransferRefused::OtherBudget))
    ));
}

/// A key put twice holds, and pays for, its last value only.
#[test]
fn a_built_map_pays_for_what_it_holds() {
    let budget = QueryBudget::new(AMPLE);
    let mut map = MapBuilder::new(&budget);
    map.put("k", Evaluated::Borrowed(&text('a'))).unwrap();
    map.put("k", Evaluated::Borrowed(&Value::Int(1))).unwrap();
    let map = map.finish();
    assert_eq!(
        map.as_value(),
        &Value::Map([("k".into(), Value::Int(1))].into())
    );
    paid_exactly(&map);
}

/// Joining needs room for the result alone, and no room makes nothing.
#[test]
fn a_joined_string_is_charged_before_it_is_made() {
    let budget = QueryBudget::new(4);
    let joined = Evaluated::joined("ab", "cd", &budget).unwrap();
    assert_eq!(joined.as_value(), &Value::String("abcd".into()));
    paid_exactly(&joined);
    assert!(matches!(
        Evaluated::joined("a", "", &budget),
        Err(BudgetStop::Memory { .. })
    ));
}

/// A document's values convert under a charge of just what they become.
#[test]
fn a_converted_value_is_paid_exactly() {
    let budget = QueryBudget::new(AMPLE);
    for document in [
        rmpv::Value::Nil,
        rmpv::Value::from(1.5),
        rmpv::Value::from(7),
        rmpv::Value::from("text"),
        rmpv::Value::Binary(vec![1, 2, 3]),
        rmpv::Value::Array(vec!["a".into(), 1.into()]),
        rmpv::Value::Map(vec![("k".into(), "v".into())]),
    ] {
        paid_exactly(&Evaluated::converted(&document, &budget).unwrap());
    }
    assert_eq!(budget.memory_used(), 0);
}

/// A variable bound inside an expression hides the row's of that name with
/// its properties, and only inside; the innermost binding wins.
#[test]
fn an_inner_variable_hides_the_rows() {
    let row: Row = [
        ("x".to_string(), Value::Int(1)),
        ("x.name".to_string(), Value::Int(2)),
        ("y".to_string(), Value::Int(3)),
    ]
    .into_iter()
    .collect();
    let outer = Scope::from(&row);
    let (first, second) = (Value::Int(10), Value::Int(20));
    let bound = outer.bind("x", &first);
    let inner = outer.within(&bound);
    let again = inner.bind("x", &second);
    let innermost = inner.within(&again);

    assert_eq!(outer.get("x"), Some(&Value::Int(1)));
    assert_eq!(inner.get("x"), Some(&first));
    assert_eq!(innermost.get("x"), Some(&second));
    assert_eq!(innermost.get("y"), Some(&Value::Int(3)));
    assert_eq!(outer.column("x", "name"), Some(&Value::Int(2)));
    assert_eq!(inner.column("x", "name"), None);
    assert!(inner.hides("x") && !inner.hides("y") && !outer.hides("x"));
    assert_eq!(inner.read_path("x", &["name"]).to_value(), Value::Null);
}

/// A row inside another reads its own columns first, then the outer one's
/// where they are; every column is listed once, in the order of the names. A
/// variable bound inside the expression hides both.
#[test]
fn a_row_inside_another_reads_both() {
    let row = |columns: &[(&str, i64)]| -> Row {
        columns
            .iter()
            .map(|(name, value)| ((*name).to_owned(), Value::Int(*value)))
            .collect()
    };
    let inner = row(&[("b", 1), ("b.x", 2), ("d", 3)]);
    let outer = row(&[("a", 10), ("b", 11), ("b.y", 12), ("c.k.l", 13), ("e", 14)]);
    let scope = Scope::from(&outer).around(&inner);

    assert_eq!(scope.get("b"), Some(&Value::Int(1)));
    assert_eq!(scope.get("a"), Some(&Value::Int(10)));
    assert_eq!(scope.get("z"), None);
    assert_eq!(scope.column("b", "x"), Some(&Value::Int(2)));
    assert_eq!(scope.column("b", "y"), Some(&Value::Int(12)));
    assert_eq!(scope.read_path("b", &["y"]).to_value(), Value::Int(12));
    assert_eq!(scope.read_path("c", &["k", "l"]).to_value(), Value::Int(13));
    let listed: Vec<_> = scope
        .row_columns()
        .map(|(name, value)| (name, value.as_int().unwrap()))
        .collect();
    assert_eq!(
        listed,
        [
            ("a", 10),
            ("b", 1),
            ("b.x", 2),
            ("b.y", 12),
            ("c.k.l", 13),
            ("d", 3),
            ("e", 14)
        ]
    );
    let hidden = Value::Int(20);
    let bound = scope.bind("a", &hidden);
    let within = scope.within(&bound);
    assert_eq!(within.get("a"), Some(&hidden));
    assert_eq!(within.get("e"), Some(&Value::Int(14)));
}

/// An element found to be a relationship while its list was evaluated goes
/// into a subquery's outer row as one, in place of what the row kept of the
/// name, and the copy is paid for at no less than it takes.
#[test]
fn a_copied_scope_keeps_what_an_element_was_found_to_be() {
    use crate::plan::origin::Origin;
    let mut outer = Row::new();
    outer.insert("x".to_owned(), Value::Int(1));
    outer.insert(kind_column("x"), Value::Int(7));
    let (scope, second) = (Scope::from(&outer), Value::Int(20));
    let elements = Elements {
        kind: ElementKind::Differs,
        ..Elements::VALUES
    };
    let found = Kind::Told(Origin::list_of(Origin::Relationship));
    let written = found.written();
    let element = scope.bind_element("x", &second, &elements, Some(found));
    let within = scope.within(&element);
    let mut copied = Row::new();
    within.copy_into(&mut copied);
    let expected: Row = [
        ("x".to_owned(), second.clone()),
        (kind_column("x"), written),
    ]
    .into();
    assert_eq!(copied, expected);
    let paid = within.copied_columns().growth_of(0);
    assert!(paid >= crate::executor::row::row_columns_bytes(&copied));
}

/// What a subquery reads as its outer row is the scope as it stands: a
/// variable bound inside the expression replaces the row's of that name with
/// all its columns, the nearest one wins, and an element brings the columns
/// read of it. No column of a name that only begins alike is lost.
#[test]
fn a_scope_is_copied_as_it_reads() {
    let budget = std::sync::Arc::new(QueryBudget::new(1 << 20));
    let row = |columns: &[(&str, i64)]| -> Row {
        columns
            .iter()
            .map(|(name, value)| ((*name).to_owned(), Value::Int(*value)))
            .collect()
    };
    let outer = row(&[("x", 1), ("x.k", 2), ("x.gone", 3), ("xy", 4), ("xy.k", 5)]);
    let scope = Scope::from(&outer);
    let (first, second) = (Value::Int(10), Value::Int(20));
    let hidden = scope.bind("x", &first);
    let inner = scope.within(&hidden);
    let elements = |kind| Elements {
        kind,
        ..Elements::VALUES
    };
    // A number is a node's id only where the plan says so, and NULL never is.
    let number = inner.bind_element("x", &second, &elements(ElementKind::Value), None);
    let missing = inner.bind_element("x", &Value::Null, &elements(ElementKind::Node), None);
    assert!(!hidden.unread() && !number.unread() && !missing.unread());
    let element = inner.bind_element("x", &second, &elements(ElementKind::Node), None);
    assert!(element.unread());
    let mut columns = BoundColumns::new(Row::new(), budget.hold_for_query(0).unwrap());
    columns.add("x", "k", Value::Int(21)).unwrap();
    element.keep_columns(Some(columns));
    assert!(!element.unread());
    let within = inner.within(&element);

    assert_eq!(within.column("x", "k"), Some(&Value::Int(21)));
    assert_eq!(within.column("x", "gone"), None);
    // The enclosing correlation, some of whose columns the scope hides.
    let mut copied = row(&[("x.old", 6), ("z", 7)]);
    within.copy_into(&mut copied);
    assert_eq!(
        copied,
        row(&[("x", 20), ("x.k", 21), ("xy", 4), ("xy.k", 5), ("z", 7)])
    );
    for (column, value) in &copied {
        let read = within.column_named(column);
        assert_eq!(read.is_some(), column != "z", "{column}");
        assert!(read.is_none_or(|read| read == value), "{column}");
    }
    assert_eq!(within.column_named("x.gone"), None);

    drop(element);
    assert_eq!(
        budget.memory_used(),
        0,
        "the element's columns are paid back"
    );
}

/// A path reads the longest column it names, then inside what that holds.
#[test]
fn a_path_reads_columns_before_documents() {
    let nested = rmpv::Value::Map(vec![("c".into(), 1.into())]);
    let document = rmpv::Value::Map(vec![("b".into(), nested)]);
    let row: Row = [
        ("n.a".to_string(), Value::Document(document)),
        ("n.a.d".to_string(), Value::Int(2)),
        (
            "m".to_string(),
            Value::Map([("k".to_string(), Value::Int(3))].into()),
        ),
    ]
    .into_iter()
    .collect();
    let scope = Scope::from(&row);
    let read = |variable: &str, path: &[&str]| scope.read_path(variable, path).to_value();
    assert_eq!(read("n", &["a", "b", "c"]), Value::Int(1));
    assert_eq!(read("n", &["a", "d"]), Value::Int(2));
    assert_eq!(read("n", &["a", "b", "z"]), Value::Null);
    assert_eq!(read("m", &["k"]), Value::Int(3));
    assert_eq!(read("m", &["k", "z"]), Value::Null);
    assert_eq!(read("absent", &["a"]), Value::Null);
}

/// A path goes through maps in maps, and into a document one holds. A longer
/// column still comes before what a map has under the same name, and what the
/// expression binds before the row's.
#[test]
fn a_path_goes_through_nested_maps() {
    let map = |key: &str, value| Value::Map([(key.to_string(), value)].into());
    let document = rmpv::Value::Map(vec![("d".into(), 4.into())]);
    let row: Row = [
        ("m".to_string(), map("a", map("b", Value::Int(1)))),
        ("m.z".to_string(), map("b", Value::Int(2))),
        ("x".to_string(), map("a", Value::Document(document))),
    ]
    .into_iter()
    .collect();
    let scope = Scope::from(&row);
    let read = |scope: &Scope<'_>, variable: &str, path: &[&str]| {
        scope.read_path(variable, path).to_value()
    };
    assert_eq!(read(&scope, "m", &["a", "b"]), Value::Int(1));
    assert_eq!(read(&scope, "m", &["z", "b"]), Value::Int(2));
    assert_eq!(read(&scope, "m", &["a", "b", "c"]), Value::Null);
    assert_eq!(read(&scope, "m", &["a", "c", "b"]), Value::Null);
    assert_eq!(read(&scope, "x", &["a", "d"]), Value::Int(4));

    let bound = map("a", map("b", Value::Int(3)));
    let local = scope.bind("m", &bound);
    let inner = scope.within(&local);
    assert_eq!(read(&inner, "m", &["a", "b"]), Value::Int(3));
    assert_eq!(read(&inner, "m", &["z", "b"]), Value::Null);
}
