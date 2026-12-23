use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::Value;

use super::*;
use crate::index::text_registry::FindError;

fn over(names_instants: bool) -> TextSearches {
    let text = |property: &str| SearchedText {
        label: Some("Post".to_owned()),
        property: property.to_owned(),
    };
    TextSearches::over(Some(Arc::new(SharedSearches {
        searched: vec![text("body"), text("title")],
        names_instants,
    })))
}

/// What a search did for its view.
#[derive(Debug, PartialEq)]
enum Did {
    Took,
    ReadOwn,
    /// Read the statement's writes, could not, and took a new one.
    Retook,
    Nothing,
}

/// Search once, a view charged ten bytes and `whole` when it can read the
/// statement's writes.
fn search(searches: &mut TextSearches, budget: &Arc<QueryBudget>, whole: bool) -> Did {
    let (mut took, mut read) = (false, false);
    searches
        .view(
            |_| {
                took = true;
                let held = budget.hold_for_query(10).map_err(FindError::Budget)?;
                Ok::<_, FindError>(TextView::of_no_index(held))
            },
            |_| {
                read = true;
                Ok(whole)
            },
        )
        .expect("view");
    searches.searched();
    match (took, read) {
        (true, false) => Did::Took,
        (false, true) => Did::ReadOwn,
        (true, true) => Did::Retook,
        (false, false) => Did::Nothing,
    }
}

/// Searches of a statement run on one view; its writes are read into it once
/// after the operator that made them, and the view is taken anew only when
/// they cannot be. Bugs prevented: a commit taken between two searches, an own
/// write missed, and own writes read again by every search after one.
#[test]
fn searches_share_a_view_that_reads_own_writes() {
    let budget = Arc::new(QueryBudget::new(100));
    let mut searches = over(false);
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
    assert_eq!(search(&mut searches, &budget, true), Did::Nothing);

    let enclosing = searches.begin_write();
    searches.end_write(enclosing);
    assert_eq!(search(&mut searches, &budget, true), Did::ReadOwn);
    assert_eq!(search(&mut searches, &budget, true), Did::Nothing);

    let enclosing = searches.begin_write();
    searches.end_write(enclosing);
    assert_eq!(search(&mut searches, &budget, false), Did::Retook);
    assert_eq!(search(&mut searches, &budget, true), Did::Nothing);
    assert_eq!(budget.memory_used(), 10, "only the view in use is held");
}

/// Inside an operator that writes, every search reads the writes made so far,
/// through the end of an operator nested in it too. A write before the first
/// search costs nothing: the view is taken with it.
#[test]
fn searches_inside_a_writing_operator_read_its_writes_each_time() {
    let budget = Arc::new(QueryBudget::new(100));
    let mut searches = over(false);
    let outer = searches.begin_write();
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
    let inner = searches.begin_write();
    assert_eq!(search(&mut searches, &budget, true), Did::ReadOwn);
    searches.end_write(inner);
    assert_eq!(search(&mut searches, &budget, true), Did::ReadOwn);
    assert_eq!(search(&mut searches, &budget, true), Did::ReadOwn);
    searches.end_write(outer);
    assert_eq!(search(&mut searches, &budget, true), Did::ReadOwn);
    assert_eq!(search(&mut searches, &budget, true), Did::Nothing);

    let mut searches = over(false);
    let enclosing = searches.begin_write();
    searches.end_write(enclosing);
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
}

/// The only search of a statement keeps nothing for later.
#[test]
fn a_single_search_keeps_no_view() {
    let budget = Arc::new(QueryBudget::new(100));
    let mut searches = TextSearches::over(None);
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
    assert_eq!(budget.memory_used(), 0);
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
}

/// A view that could not be taken, or not brought up to date, is an error of
/// that search with nothing kept, and the next one takes it anew. Bug
/// prevented: a view that had read half of the statement's writes searched.
#[test]
fn a_view_that_failed_is_not_kept() {
    let budget = Arc::new(QueryBudget::new(100));
    let mut searches = over(false);
    let failed = FindError::Failed("unread".to_owned());
    let found = searches.view(|_| Err(failed.clone()), |_| Ok(true)).err();
    assert_eq!(found, Some(failed.clone()));

    assert_eq!(search(&mut searches, &budget, true), Did::Took);
    let enclosing = searches.begin_write();
    searches.end_write(enclosing);
    let found = searches
        .view(
            |_| Err(FindError::Failed("taken".to_owned())),
            |_| Err(failed.clone()),
        )
        .err();
    assert_eq!(found, Some(failed));
    assert_eq!(budget.memory_used(), 0);
    assert_eq!(search(&mut searches, &budget, true), Did::Took);
}

/// A view is taken for every instant the plan names and the statement's own,
/// each once and ascending; an expression is evaluated once and its value
/// found by where it stands, not by what it says. Bug prevented: a clock read
/// again by a later search named an instant the view was not taken for.
#[test]
fn the_instants_of_a_plan_are_evaluated_once() {
    let parsed = crate::cypher::parser::parse(
        "MATCH (p:Post), (q:Post) WHERE temporal_active_at(p, 5) AND temporal_active_at(q, 5) \
         AND text_match(p.title, 'fox') AND text_match(q.body, 'hen') RETURN p",
    )
    .expect("parse");
    let mut plan = crate::planner::builder::build_logical_plan(&parsed).expect("plan");
    let mut searches = over(true);
    // Every evaluation gives another value, as a clock does.
    let clock = core::cell::Cell::new(40);
    searches.name_instants(&mut plan.root, |at| {
        assert_eq!(*at, Expr::Literal(Value::Int(5)));
        clock.set(clock.get() - 10);
        Some(clock.get())
    });
    assert_eq!(clock.get(), 20, "one evaluation for each place");

    let mut found = Vec::new();
    for_each_instant_of(&mut plan.root, &mut |_, at| {
        found.push(searches.instant(at))
    });
    assert_eq!(found, [Some(30), Some(20)]);
    assert_eq!(searches.instant(&Expr::Literal(Value::Int(5))), None);
    assert_eq!(searches.instants(20, 25), [20, 25, 30]);

    // Nothing is learnt where nothing is shared, and one search needs its own
    // instant alone.
    let mut alone = TextSearches::over(None);
    alone.name_instants(&mut plan.root, |_| Some(1));
    assert_eq!(alone.instants(20, 25), [20]);
}
