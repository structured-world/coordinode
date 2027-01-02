use coordinode_core::budget::Unmetered;

use super::*;
use crate::executor::Row;
use crate::executor::members::Declared;

fn budget() -> Arc<QueryBudget> {
    Arc::new(QueryBudget::new(1 << 20))
}

const NODES: Kind = Kind::Told(Origin::Node);
const RELATIONSHIPS: Kind = Kind::Told(Origin::Relationship);

/// The kinds of a list of `runs`, each so many elements of a kind.
fn list(runs: &[(Kind, usize)], budget: &Arc<QueryBudget>) -> Kind {
    let mut kinds = KindList::new(budget).unwrap();
    for (kind, count) in runs {
        kinds.push(kind.clone(), *count).unwrap();
    }
    kinds.finish()
}

/// What each of the first `count` elements of `list` is.
fn each(list: &Kind, count: usize) -> Vec<ElementKind> {
    (0..count).map(|at| list.element(at).as_element()).collect()
}

/// Elements of one kind that follow each other are kept as one, and each is
/// told by its place; past the end there is a value.
#[test]
fn a_list_is_kept_by_runs() {
    use ElementKind::{Node, Relationship, Value};
    let budget = budget();
    let kinds = list(
        &[(NODES, 2), (NODES, 3), (Kind::VALUE, 0), (RELATIONSHIPS, 1)],
        &budget,
    );
    assert_eq!(kinds.runs().unwrap().count(), 2);
    assert_eq!(
        each(&kinds, 7),
        [Node, Node, Node, Node, Node, Relationship, Value]
    );
}

/// A part of a list, the list reversed and two lists joined keep each
/// element's own kind, at the edges of a run as well as inside one.
#[test]
fn slicing_reversing_and_joining_follow_the_elements() {
    use ElementKind::{Node, Relationship, Value as Plain};
    let budget = budget();
    let kinds = list(&[(NODES, 2), (Kind::VALUE, 1), (RELATIONSHIPS, 2)], &budget);
    assert_eq!(
        each(&kinds.slice(1, 4, &budget).unwrap(), 4),
        [Node, Plain, Relationship, Plain]
    );
    assert_eq!(each(&kinds.slice(3, 3, &budget).unwrap(), 1), [Plain]);
    assert_eq!(
        each(&kinds.reversed(&budget).unwrap(), 5),
        [Relationship, Relationship, Plain, Node, Node]
    );

    let mut joined = KindList::new(&budget).unwrap();
    let five = Value::Array(vec![Value::Null; 5]);
    joined.append(&kinds, &five).unwrap();
    // Not a list: added as the one element it is.
    joined.append(&NODES, &Value::Int(1)).unwrap();
    // A list the plan told of whole.
    let told = Kind::Told(Origin::list_of(Origin::Relationship));
    let two = Value::Array(vec![Value::Null; 2]);
    joined.append(&told, &two).unwrap();
    assert_eq!(
        each(&joined.finish(), 8),
        [
            Node,
            Node,
            Plain,
            Relationship,
            Relationship,
            Node,
            Relationship,
            Relationship
        ]
    );
}

/// The last of equal keys tells an entry, as it gives the map's value, and a
/// key the map lacks is a value.
#[test]
fn a_map_is_told_by_its_entries() {
    let budget = budget();
    let mut kinds = KindMap::new(&budget).unwrap();
    kinds.put("a", Kind::VALUE).unwrap();
    kinds.put("b", RELATIONSHIPS).unwrap();
    kinds.put("a", NODES).unwrap();
    let kinds = kinds.finish();
    assert_eq!(kinds.entry("a").as_element(), ElementKind::Node);
    assert_eq!(kinds.entry("b").as_element(), ElementKind::Relationship);
    assert_eq!(kinds.entry("c").as_element(), ElementKind::Value);
    // Neither is an element of the other.
    assert_eq!(kinds.element(0).as_element(), ElementKind::Value);
    assert_eq!(NODES.entry("a").as_element(), ElementKind::Value);
}

/// What a row keeps reads back as it was written, whatever lies in what, and
/// takes no more than was paid for it.
#[test]
fn written_kinds_read_back() {
    let budget = budget();
    let inner = list(&[(NODES, 1), (Kind::VALUE, 2)], &budget);
    let mut entries = KindMap::new(&budget).unwrap();
    entries.put("ns", inner.clone()).unwrap();
    entries.put("r", RELATIONSHIPS).unwrap();
    let map = entries.finish();
    let outer = list(&[(inner, 1), (map, 1), (NODES, 3)], &budget);

    let written = outer.written();
    assert!(written.held_bytes() <= SLOT + outer.written_bytes());
    let read = kind_kept(&written, &budget).unwrap();
    assert_eq!(read.written(), written);
    let nested = read.element(0);
    assert_eq!(
        each(&nested, 3),
        [ElementKind::Node, ElementKind::Value, ElementKind::Value]
    );
    let map = read.element(1);
    assert_eq!(map.entry("ns").element(0).as_element(), ElementKind::Node);
    assert_eq!(map.entry("r").as_element(), ElementKind::Relationship);
    assert_eq!(read.element(4).as_element(), ElementKind::Node);

    // Alike throughout, a list needs no lengths, and an empty one is empty.
    let alike = list(&[(NODES, 1000)], &budget);
    assert_eq!(alike.written(), Value::Array(vec![Value::Int(NODE)]));
    let alike = kind_kept(&alike.written(), &budget).unwrap();
    assert_eq!(alike.element(999).as_element(), ElementKind::Node);
    let empty = kind_kept(&list(&[], &budget).written(), &budget).unwrap();
    assert_eq!(empty.element(0).as_element(), ElementKind::Value);
    // Told by the plan, written the same way.
    let told = Kind::Told(Origin::list_of(Origin::Node));
    assert_eq!(told.written(), Value::Array(vec![Value::Int(NODE)]));
    assert!(told.written().held_bytes() <= SLOT + told.written_bytes());
}

/// A node keeps the version it was bound in through a list, a map and a row,
/// apart from the same node in another; as a value it is one node in all.
/// Bug prevented: a change of an element found no version to change.
#[test]
fn versions_are_kept_beside_nodes() {
    let budget = budget();
    let kinds = list(
        &[(Kind::Version(7), 2), (Kind::Version(9), 1), (NODES, 1)],
        &budget,
    );
    assert_eq!(kinds.runs().unwrap().count(), 3);
    let versions =
        |kinds: &Kind| -> Vec<_> { (0..5).map(|at| kinds.element(at).version()).collect() };
    let expected = [Some(7), Some(7), Some(9), None, None];
    assert_eq!(versions(&kinds), expected);
    assert_eq!(kinds.element(2).as_element(), ElementKind::Node);
    assert!(!kinds.element(2).is_plain());

    let written = kinds.written();
    assert!(written.held_bytes() <= SLOT + kinds.written_bytes());
    let read = kind_kept(&written, &budget).unwrap();
    assert_eq!(versions(&read), expected);
    let mut entries = KindMap::new(&budget).unwrap();
    entries.put("n", Kind::Version(7)).unwrap();
    let entries = kind_kept(&entries.finish().written(), &budget).unwrap();
    assert_eq!(entries.entry("n").version(), Some(7));

    let (kept, other) = (Kind::Version(7).written(), Kind::Version(9));
    let id = Value::Int(1);
    for (one, two, same) in [
        (Seen::kept(Some(&kept)), Seen::of(&other), true),
        (Seen::of(&other), Seen::of(&NODES), true),
        (Seen::of(&other), Seen::Plain, false),
        (Seen::kept(Some(&kept)), Seen::Plain, false),
    ] {
        assert_eq!(same_things(&id, one, two, &mut Unmetered), Ok(same));
    }
}

/// An element and a part of a list inside a document are the same whether the
/// kind of the value is asked for or not, and either way only they are copied.
/// Bug prevented: both were NULL.
#[test]
fn a_part_of_a_document_is_the_same_with_its_kind() {
    const TEXT: usize = 4096;
    let text = |i: usize| format!("{i:0TEXT$}");
    let items: Vec<rmpv::Value> = (0..64).map(|i| text(i).into()).collect();
    let part = Value::Document(rmpv::Value::Array(items[1..3].to_vec()));
    let tags = rmpv::Value::Map(vec![("tags".into(), rmpv::Value::Array(items))]);
    let row: Row = [("d".to_string(), Value::Document(tags))]
        .into_iter()
        .collect();
    let int = |i| Box::new(Expr::Literal(Value::Int(i)));
    let list = || {
        Box::new(Expr::Property {
            base: Box::new(Expr::Variable("d".into())),
            key: "tags".into(),
        })
    };
    let element = |index| Expr::Subscript {
        base: list(),
        index: int(index),
    };
    let slice = Expr::Slice {
        base: list(),
        start: Some(int(1)),
        end: Some(int(3)),
    };
    let call = |name: &str, argument| Expr::Call {
        name: name.into(),
        args: vec![argument],
        distinct: false,
    };
    let rest = Value::Document(rmpv::Value::Array(vec![text(2).into()]));
    let differs = |parts| Told::made_of(Origin::Differs, parts);
    for (expr, expected) in [
        (element(-1), Value::String(text(63))),
        (element(64), Value::Null),
        (call("head", *list()), Value::String(text(0))),
        (call("last", *list()), Value::String(text(63))),
        (call("tail", slice.clone()), rest),
        (slice, part),
    ] {
        for told in [
            Told::of(Origin::Value),
            differs(vec![]),
            differs(vec![differs(vec![])]),
        ] {
            let budget = Arc::new(QueryBudget::new(4 * TEXT as u64));
            let mut env = Declared::nothing(&budget);
            let (value, kind) =
                told_value_of(&expr, &told, (&row).into(), &mut env, &budget).unwrap();
            assert_eq!(value.as_value(), &expected, "{expr:?} told {told:?}");
            assert!(kind.is_plain());
        }
    }
}

/// Kinds are paid for while anything holds them, and refused without room.
#[test]
fn kinds_are_paid_for_as_long_as_they_are_held() {
    let ample = budget();
    let kinds = list(&[(NODES, 1), (Kind::VALUE, 1)], &ample);
    let used = ample.memory_used();
    assert!(used > 0);
    let shared = kinds.clone();
    assert_eq!(ample.memory_used(), used, "a clone shares them");
    drop(kinds);
    assert_eq!(ample.memory_used(), used);
    drop(shared);
    assert_eq!(ample.memory_used(), 0);

    let none = Arc::new(QueryBudget::new(1));
    let refused = KindList::new(&none).map(|_| ());
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert_eq!(none.memory_used(), 0);
}
