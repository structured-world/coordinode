use alloc::string::{String, ToString};
use std::collections::BTreeMap;

use super::*;
use crate::budget::CancelFlag;

/// What each label implies, and when; a label absent implies nothing.
type Implies = BTreeMap<String, Vec<(String, Stands)>>;

fn implies(of: &[(&str, &[(&str, Stands)])]) -> Implies {
    of.iter()
        .map(|(label, implied)| {
            let implied = implied.iter().map(|(to, when)| (to.to_string(), *when));
            (label.to_string(), implied.collect())
        })
        .collect()
}

/// `layers` of `wide` labels, each implying every one of the next layer; the
/// ways from the first layer to the last are `wide` to the power of `layers`.
fn converging(layers: usize, wide: usize) -> Implies {
    let name = |layer: usize, at: usize| format!("L{layer:03}x{at:03}");
    (1..layers)
        .flat_map(|layer| (0..wide).map(move |at| (layer, at)))
        .map(|(layer, at)| {
            let next = (0..wide).map(|to| (name(layer, to), Stands::Throughout));
            (name(layer - 1, at), next.collect())
        })
        .collect()
}

/// The labels a change moves for the types `changed`, in name order. Nothing
/// stays charged to `budget`.
fn moved(of: &Implies, changed: &[&str], budget: &QueryBudget) -> Result<Vec<String>, BudgetStop> {
    let mut read = Vec::new();
    let answer = labels_moved(changed.iter().copied(), budget, |label, implied_by| {
        read.push(label.to_string());
        for (to, when) in of.get(label).into_iter().flatten() {
            implied_by(to, *when)?;
        }
        Ok::<_, BudgetStop>(())
    })
    .map(|moved| {
        let mut names: Vec<String> = moved.names().map(ToString::to_string).collect();
        names.sort_unstable();
        names
    });
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
    let asked = read.len();
    read.sort_unstable();
    read.dedup();
    assert_eq!(read.len(), asked, "a definition is read once: {read:?}");
    answer
}

fn roomy() -> QueryBudget {
    QueryBudget::new(1 << 20)
}

/// A label carried on one side only is moved, with everything reached
/// through it alone; one reached on both sides, by whichever way, is not.
#[test]
fn a_label_carried_on_one_side_only_is_moved() {
    use Stands::{After, Before, Throughout};
    let of = implies(&[
        (
            "Task",
            &[("Old", Before), ("New", After), ("Kept", Throughout)],
        ),
        ("Old", &[("Shared", Throughout), ("OldRoot", Throughout)]),
        ("New", &[("Shared", Throughout), ("NewRoot", Throughout)]),
        ("Kept", &[("Root", Throughout)]),
    ]);
    assert_eq!(
        moved(&of, &["Task"], &roomy()).unwrap(),
        ["New", "NewRoot", "Old", "OldRoot"]
    );
}

/// Implications of the same labels declared again move nothing, and neither
/// do types that imply nothing on either side, nor no type at all.
#[test]
fn an_unchanged_implication_moves_nothing() {
    let of = implies(&[(
        "Task",
        &[("Thing", Stands::Before), ("Thing", Stands::After)],
    )]);
    for changed in [&["Task"][..], &["Thing"], &[]] {
        let none: [&str; 0] = [];
        assert_eq!(moved(&of, changed, &roomy()).unwrap(), none, "{changed:?}");
    }
}

/// Each changed type is looked at by itself: what one gains is moved though
/// another carries it on both sides, and a changed type is itself moved when
/// another comes to imply it, never by its own implications.
#[test]
fn each_changed_type_is_judged_by_itself() {
    use Stands::{After, Throughout};
    let of = implies(&[
        ("Goal", &[("Thing", Throughout)]),
        ("Task", &[("Goal", After)]),
    ]);
    assert_eq!(
        moved(&of, &["Goal", "Task", "Goal"], &roomy()).unwrap(),
        ["Goal", "Thing"]
    );
    let none: [&str; 0] = [];
    assert_eq!(moved(&of, &["Goal"], &roomy()).unwrap(), none);

    // A cycle the catalog somehow holds ends the search as well.
    let of = implies(&[("A", &[("B", After)]), ("B", &[("A", Throughout)])]);
    assert_eq!(moved(&of, &["A"], &roomy()).unwrap(), ["B"]);
}

/// What a search takes grows with the labels and the implications between
/// them, not with the ways through them: of the billions of ways here it
/// needs a few kilobytes, and one label gained over all that both sides
/// share is still the only one moved.
/// Bug prevented: every way queued its own copy of the names.
#[test]
fn converging_ways_take_what_the_labels_do() {
    use Stands::{After, Throughout};
    let mut of = converging(32, 4);
    of.insert(
        "Task".into(),
        vec![("L000x000".into(), Throughout), ("Gained".into(), After)],
    );
    of.insert("Gained".into(), vec![("L000x001".into(), Throughout)]);
    let budget = QueryBudget::new(256 << 10);
    assert_eq!(
        moved(&of, &["Task"], &budget).unwrap(),
        ["Gained", "L000x001"]
    );
    let labels: usize = of.keys().map(String::len).sum();
    assert!(
        budget.memory_peak() > labels as u64,
        "the names are paid for"
    );
}

/// Without room for what it holds the search ends with the budget's refusal,
/// wherever the room ends, and keeps nothing.
#[test]
fn a_search_without_room_is_refused() {
    let of = converging(8, 8);
    let enough = roomy();
    moved(&of, &["L000x000"], &enough).unwrap();
    let peak = enough.memory_peak();
    for limit in [0, peak / 4, peak / 2, peak - 1] {
        let refused = moved(&of, &["L000x000"], &QueryBudget::new(limit));
        assert!(
            matches!(refused, Err(BudgetStop::Memory { .. })),
            "{limit}: {refused:?}"
        );
    }
    moved(&of, &["L000x000"], &QueryBudget::new(peak)).unwrap();
}

/// A search over any catalog ends once its statement is cancelled, a small
/// one included.
#[test]
fn a_cancelled_search_ends() {
    for layers in [2, 64] {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let budget = roomy().with_cancel(cancel);
        assert_eq!(
            moved(&converging(layers, 8), &["L000x000"], &budget),
            Err(BudgetStop::Cancelled)
        );
    }
}

/// What reading a definition fails with reaches the caller unchanged.
#[test]
fn a_definition_that_cannot_be_read_ends_the_search() {
    #[derive(Debug, PartialEq)]
    enum Failure {
        Stopped,
        Unreadable,
    }
    impl From<BudgetStop> for Failure {
        fn from(_: BudgetStop) -> Self {
            Self::Stopped
        }
    }
    let budget = roomy();
    let read = labels_moved(["Task"], &budget, |label, implied_by| match label {
        "Task" => Ok(implied_by("Thing", Stands::After)?),
        _ => Err(Failure::Unreadable),
    });
    assert_eq!(read.err(), Some(Failure::Unreadable));
    assert_eq!(budget.memory_used(), 0);
}
