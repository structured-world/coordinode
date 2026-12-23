use super::*;
use crate::cypher::parser::parse;
use crate::planner::builder::build_logical_plan;

fn shared(statement: &str) -> Option<Arc<SharedSearches>> {
    let mut plan = build_logical_plan(&parse(statement).expect("parse")).expect("plan");
    shared_text_searches(&mut plan)
}

fn text(label: Option<&str>, property: &str) -> SearchedText {
    SearchedText {
        label: label.map(str::to_owned),
        property: property.to_owned(),
    }
}

/// What `statement`, which searches more than once, searches.
fn searched(statement: &str) -> Vec<SearchedText> {
    shared(statement).expect("it shares").searched.clone()
}

/// One search has no other to disagree with, so nothing is taken together
/// for it, nor for a statement without any.
#[test]
fn a_statement_with_one_search_shares_nothing() {
    for statement in [
        "MATCH (p:Post) WHERE p.n = 1 RETURN p",
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') RETURN p",
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') SET p.seen = 1",
    ] {
        assert_eq!(shared(statement), None, "{statement}");
    }
}

/// Each search is known by the property and the label its pattern proves:
/// under a write, and in the branches of a union that call different labels'
/// nodes by one name. Bug prevented: known by the property alone, a search
/// took the indexes of labels no node of it carries.
#[test]
fn a_search_is_known_by_its_own_label_and_property() {
    let post = [text(Some("Post"), "body"), text(Some("Post"), "title")];
    for statement in [
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') RETURN p",
        "MATCH (p:Post) WHERE text_match(p.title, 'fox') AND text_match(p.body, 'hen') \
         SET p.seen = 1 RETURN p",
    ] {
        assert_eq!(searched(statement), post, "{statement}");
    }
    assert_eq!(
        searched(
            "MATCH (p:Post) WHERE text_match(p.title, 'fox') RETURN p.n AS n \
             UNION ALL MATCH (p:Page) WHERE text_match(p.body, 'hen') RETURN p.n AS n"
        ),
        [text(Some("Page"), "body"), text(Some("Post"), "title")]
    );
    // One pair searched twice is taken once.
    assert_eq!(
        searched(
            "MATCH (p:Post), (q:Post) WHERE text_match(p.title, 'fox') \
             AND text_match(q.title, 'hen') RETURN p, q"
        ),
        [text(Some("Post"), "title")]
    );
}

/// No label is claimed where the pattern proves none.
#[test]
fn a_search_of_an_unlabelled_variable_names_no_label() {
    assert_eq!(
        searched(
            "MATCH (p), (q:Page) WHERE text_match(p.title, 'fox') \
             AND text_match(q.body, 'hen') RETURN p, q"
        ),
        [text(None, "title"), text(Some("Page"), "body")]
    );
}

/// The one search of a subquery runs for each row of the statement around it,
/// and those runs have to agree.
#[test]
fn a_search_repeated_for_each_row_is_shared() {
    assert_eq!(
        searched(
            "MATCH (a:Author) WHERE EXISTS { MATCH (a)-[:WROTE]->(p:Post) \
             WHERE text_match(p.body, 'fox') } RETURN a"
        ),
        [text(Some("Post"), "body")]
    );
}

/// Whether a statement may search at another valid-time instant than its own
/// is known, and each such instant is found with its variable.
#[test]
fn the_instants_a_statement_names_are_found() {
    let both = "text_match(p.title, 'fox') AND text_match(p.body, 'hen')";
    let now = shared(&format!("MATCH (p:Post) WHERE {both} RETURN p")).expect("shared");
    assert!(!now.names_instants);

    let named = format!("MATCH (p:Post) WHERE temporal_active_at(p, 5) AND {both} RETURN p");
    assert!(shared(&named).expect("shared").names_instants);
    let mut plan = build_logical_plan(&parse(&named).expect("parse")).expect("plan");
    let mut found = Vec::new();
    for_each_instant_of(&mut plan.root, &mut |variable, at| {
        found.push((variable.to_owned(), at.clone()));
    });
    assert_eq!(
        found,
        [(
            "p".to_owned(),
            Expr::Literal(coordinode_core::graph::types::Value::Int(5))
        )]
    );
}
