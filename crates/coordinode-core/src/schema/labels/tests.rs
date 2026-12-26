use std::cell::RefCell;
use std::collections::HashMap;

use super::*;
use crate::schema::definition::{PropertyDef, PropertyType};

/// A catalog of label definitions; a label absent from it is undeclared.
/// Each name met gets the next id, in the order it is first met, as the
/// catalog hands them out.
#[derive(Default)]
struct Catalog {
    schemas: HashMap<String, LabelSchema>,
    ids: RefCell<Vec<String>>,
}

impl Catalog {
    fn with(mut self, schema: LabelSchema) -> Self {
        self.id(&schema.name);
        self.schemas.insert(schema.name.clone(), schema);
        self
    }

    fn id(&self, name: &str) -> LabelId {
        let mut ids = self.ids.borrow_mut();
        let at = match ids.iter().position(|n| n == name) {
            Some(at) => at,
            None => {
                ids.push(name.to_string());
                ids.len() - 1
            }
        };
        LabelId::new(u32::try_from(at).unwrap() + 1).unwrap()
    }

    fn name(&self, id: LabelId) -> String {
        self.ids.borrow()[id.get() as usize - 1].clone()
    }

    fn names(&self, ids: &[LabelId]) -> Vec<String> {
        ids.iter().map(|id| self.name(*id)).collect()
    }

    fn facts(&self, label: LabelId) -> Result<LabelFacts, String> {
        Ok(match self.schemas.get(&self.name(label)) {
            Some(schema) => LabelFacts {
                kind: schema.kind(),
                implies: schema.implies().iter().map(|l| self.id(l)).collect(),
            },
            None => LabelFacts::default(),
        })
    }

    /// The stored labels of a node written with `labels`, by name.
    fn resolve(&self, labels: &[&str]) -> Result<Vec<String>, LabelKindError> {
        let ids: Vec<LabelId> = labels.iter().map(|l| self.id(l)).collect();
        resolve_node_labels(&ids, |l| self.facts(l))
            .expect("catalog never fails")
            .map(|resolved| self.names(&resolved.labels))
    }

    fn implied(&self, label: &str) -> Result<ImpliedLabels, LabelKindError> {
        compile_implied(self.id(label), |l| self.facts(l)).expect("catalog never fails")
    }

    /// Every label a node written with `labels` carries.
    fn membership(&self, labels: &[&str]) -> Vec<String> {
        let stored: Vec<LabelId> = self
            .resolve(labels)
            .expect("labels type a node")
            .iter()
            .map(|l| self.id(l))
            .collect();
        let implied = compile_implied(stored[0], |l| self.facts(l))
            .expect("catalog never fails")
            .expect("no cycle");
        Membership::new(&stored, &implied)
            .iter()
            .map(|l| self.name(l))
            .collect()
    }

    fn check(&self, schema: &LabelSchema) -> Result<(), LabelDeclarationError> {
        check_label_declaration(schema, |l| Ok::<_, String>(self.schemas.get(l).cloned()))
            .expect("catalog never fails")
    }
}

fn type_label(name: &str, implies: &[&str], props: &[(&str, PropertyType)]) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_implies(implies.iter().map(|l| (*l).to_string()).collect());
    for (prop, ty) in props {
        schema.add_property(PropertyDef::new(*prop, ty.clone()));
    }
    schema
}

fn auxiliary(name: &str) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_auxiliary();
    schema
}

/// Thing <- Goal, with Activity and Policy auxiliary: the shape a consumer
/// with scope labels and ancestor labels declares.
fn goals() -> Catalog {
    Catalog::default()
        .with(type_label("Thing", &[], &[("title", PropertyType::String)]))
        .with(type_label(
            "Goal",
            &["Thing"],
            &[
                ("title", PropertyType::String),
                ("due", PropertyType::Timestamp),
            ],
        ))
        .with(auxiliary("Activity"))
        .with(auxiliary("Policy"))
}

// --- resolve_node_labels ---

/// A single undeclared label is a FLEXIBLE type label, stored unchanged.
#[test]
fn a_single_undeclared_label_is_its_own_type() {
    let labels = Catalog::default()
        .resolve(&["User"])
        .expect("one type label");
    assert_eq!(labels, ["User"]);
}

/// The primary label is found by kind, so the order labels are written in
/// changes nothing that is stored.
#[test]
fn label_order_does_not_choose_the_primary_label() {
    let catalog = goals();
    let a = catalog.resolve(&["Activity", "Goal"]).expect("one type");
    let b = catalog.resolve(&["Goal", "Activity"]).expect("one type");
    assert_eq!(a, b);
    assert_eq!(a, ["Goal", "Activity"]);
}

/// A record stores its type and its own auxiliary labels; the labels the
/// type implies are its type's, carried by the node without being stored,
/// so a match on the ancestor finds it.
#[test]
fn implied_labels_are_carried_not_stored() {
    let catalog = goals();
    assert_eq!(catalog.resolve(&["Goal"]).expect("one type"), ["Goal"]);
    assert_eq!(catalog.membership(&["Goal"]), ["Goal", "Thing"]);
}

/// An implied label written beside its implying type is not a second type,
/// and writing it does not make it the node's own.
#[test]
fn a_written_implied_label_is_not_a_second_type() {
    let catalog = goals();
    let labels = catalog
        .resolve(&["Thing", "Goal"])
        .expect("Thing is implied");
    assert_eq!(labels, ["Goal"]);
    assert_eq!(catalog.membership(&["Thing", "Goal"]), ["Goal", "Thing"]);
}

/// Implication is transitive.
#[test]
fn implied_labels_are_closed_transitively() {
    let catalog = Catalog::default()
        .with(type_label("Entity", &[], &[]))
        .with(type_label("Thing", &["Entity"], &[]))
        .with(type_label("Goal", &["Thing"], &[]));
    assert_eq!(
        catalog.names(catalog.implied("Goal").expect("no cycle").as_slice()),
        ["Entity", "Thing"]
    );
    assert_eq!(catalog.membership(&["Goal"]), ["Goal", "Entity", "Thing"]);
    let labels = catalog
        .resolve(&["Entity", "Goal"])
        .expect("Entity is implied");
    assert_eq!(labels, ["Goal"]);
}

/// The node's own auxiliary labels and its type's implied ones merge in id
/// order, a label in both carried once; membership answers for each.
#[test]
fn membership_merges_implied_and_auxiliary_labels() {
    // Ids in order of declaration: Thing, Goal, Activity, Policy, Thingamajig.
    let catalog = goals().with(auxiliary("Thingamajig"));
    let members = catalog.membership(&["Goal", "Thingamajig", "Activity"]);
    assert_eq!(members, ["Goal", "Thing", "Activity", "Thingamajig"]);
    let stored = [catalog.id("Goal"), catalog.id("Activity")];
    let implied = catalog.implied("Goal").expect("no cycle");
    let membership = Membership::new(&stored, &implied);
    for label in ["Goal", "Activity", "Thing"] {
        assert!(membership.contains(catalog.id(label)), "{label}");
    }
    assert!(!membership.contains(catalog.id("Policy")));
    assert_eq!(membership.primary(), Some(catalog.id("Goal")));
    assert_eq!(membership.len(), 3);
}

/// The first escape: an undeclared label beside a STRICT type is a second
/// type label, so it cannot switch the type's schema off.
#[test]
fn an_undeclared_label_beside_a_type_is_a_second_type() {
    let catalog = goals();
    let err = catalog.resolve(&["Extra", "Goal"]).expect_err("two types");
    assert_eq!(
        err,
        LabelKindError::TwoTypeLabels {
            first: catalog.id("Extra"),
            second: catalog.id("Goal"),
        }
    );
    assert_eq!(
        err.describe(|l| catalog.name(l)),
        "node has two type labels :Extra and :Goal, neither implying the other"
    );
}

/// The second escape: an auxiliary label alone types nothing.
#[test]
fn an_auxiliary_label_alone_is_refused() {
    let catalog = goals();
    let err = catalog.resolve(&["Activity"]).expect_err("no type");
    assert_eq!(
        err,
        LabelKindError::NoTypeLabel {
            labels: vec![catalog.id("Activity")],
        }
    );
    assert_eq!(
        err.describe(|l| catalog.name(l)),
        "node has no type label: :Activity are all auxiliary"
    );
}

/// Two auxiliary labels without a type are no better than one.
#[test]
fn two_auxiliary_labels_without_a_type_are_refused() {
    let err = goals()
        .resolve(&["Activity", "Policy"])
        .expect_err("no type");
    assert!(matches!(err, LabelKindError::NoTypeLabel { .. }), "{err:?}");
}

/// A node with no label at all has no type label either.
#[test]
fn no_label_is_refused() {
    let err = goals().resolve(&[]).expect_err("no type");
    assert_eq!(err, LabelKindError::NoTypeLabel { labels: vec![] });
}

/// Two declared types that do not imply each other are refused, not merged.
#[test]
fn two_unrelated_declared_types_are_refused() {
    let catalog = goals().with(type_label("Person", &[], &[]));
    let err = catalog.resolve(&["Goal", "Person"]).expect_err("two types");
    assert!(
        matches!(err, LabelKindError::TwoTypeLabels { .. }),
        "{err:?}"
    );
}

/// A label written twice is stored once.
#[test]
fn a_repeated_label_is_stored_once() {
    let labels = goals()
        .resolve(&["Goal", "Activity", "Goal", "Activity"])
        .expect("one type");
    assert_eq!(labels, ["Goal", "Activity"]);
}

/// A cycle the catalog somehow holds leaves no primary label among types
/// written together, and compiling what a type implies says so instead of
/// looping.
#[test]
fn an_implication_cycle_is_refused() {
    let catalog = Catalog::default()
        .with(type_label("A", &["B"], &[]))
        .with(type_label("B", &["A"], &[]));
    let err = catalog.resolve(&["A", "B"]).expect_err("cycle");
    assert!(
        matches!(err, LabelKindError::ImplicationCycle { .. }),
        "{err:?}"
    );
    let err = catalog.implied("A").expect_err("cycle");
    assert!(
        matches!(err, LabelKindError::ImplicationCycle { .. }),
        "{err:?}"
    );
}

/// The catalog's own failure reaches the caller unchanged.
#[test]
fn a_catalog_failure_is_returned() {
    let labels = [LabelId::new(1).unwrap()];
    let err = resolve_node_labels(&labels, |_| Err::<LabelFacts, _>("unreadable"))
        .expect_err("catalog failure");
    assert_eq!(err, "unreadable");
}

// --- check_label_declaration ---

/// The declarations of the documented example are accepted.
#[test]
fn the_documented_declarations_are_accepted() {
    let catalog = goals();
    for label in ["Thing", "Goal", "Activity"] {
        catalog.check(&catalog.schemas[label]).expect(label);
    }
}

/// An auxiliary label declares nothing a type label carries.
#[test]
fn an_auxiliary_label_declares_nothing() {
    let catalog = Catalog::default();
    let mut with_props = auxiliary("Scope");
    with_props.add_property(PropertyDef::new("x", PropertyType::Int));
    let mut temporal = auxiliary("Scope");
    temporal.set_temporal(true);
    let mut implying = auxiliary("Scope");
    implying.set_implies(vec!["Thing".into()]);
    for (schema, what) in [
        (with_props, "properties"),
        (temporal, "TEMPORAL"),
        (implying, "IMPLIES"),
    ] {
        assert_eq!(
            catalog.check(&schema),
            Err(LabelDeclarationError::AuxiliaryDeclares {
                label: "Scope".into(),
                what,
            })
        );
    }
}

/// A type cannot imply itself, directly or through another label.
#[test]
fn a_type_cannot_imply_itself() {
    let catalog = Catalog::default();
    let direct = type_label("Goal", &["Goal"], &[]);
    assert_eq!(
        catalog.check(&direct),
        Err(LabelDeclarationError::ImpliesItself {
            label: "Goal".into(),
            path: vec![],
        })
    );
    let catalog = catalog.with(type_label("Thing", &["Goal"], &[]));
    let through = type_label("Goal", &["Thing"], &[]);
    assert_eq!(
        catalog.check(&through),
        Err(LabelDeclarationError::ImpliesItself {
            label: "Goal".into(),
            path: vec!["Thing".into()],
        })
    );
}

/// An auxiliary label is never implied: it would type no node and carry no
/// schema, so naming it in IMPLIES is a mistake.
#[test]
fn a_type_cannot_imply_an_auxiliary_label() {
    let catalog = goals();
    let schema = type_label("Task", &["Activity"], &[]);
    assert_eq!(
        catalog.check(&schema),
        Err(LabelDeclarationError::ImpliesAuxiliary {
            label: "Task".into(),
            implied: "Activity".into(),
        })
    );
}

/// The implying schema lists every property of an implied label, so the
/// primary schema is the node's complete property list.
#[test]
fn an_implied_property_must_be_declared_with_its_type() {
    let catalog = goals();
    let missing = type_label("Task", &["Thing"], &[]);
    assert_eq!(
        catalog.check(&missing),
        Err(LabelDeclarationError::ImpliedPropertyMissing {
            label: "Task".into(),
            implied: "Thing".into(),
            property: "title".into(),
            declared: "STRING".into(),
        })
    );
    let other_type = type_label("Task", &["Thing"], &[("title", PropertyType::Int)]);
    assert!(matches!(
        catalog.check(&other_type),
        Err(LabelDeclarationError::ImpliedPropertyMissing { .. })
    ));
}

/// Properties of a transitively implied label count too.
#[test]
fn a_transitively_implied_property_must_be_declared() {
    let catalog = Catalog::default()
        .with(type_label("Entity", &[], &[("id", PropertyType::String)]))
        .with(type_label(
            "Thing",
            &["Entity"],
            &[("id", PropertyType::String)],
        ));
    let schema = type_label("Goal", &["Thing"], &[]);
    assert!(matches!(
        catalog.check(&schema),
        Err(LabelDeclarationError::ImpliedPropertyMissing { implied, .. }) if implied == "Thing"
    ));
}

/// An undeclared implied label is an implicit FLEXIBLE type declaring no
/// property, so nothing is required of the implying schema.
#[test]
fn an_undeclared_label_may_be_implied() {
    let schema = type_label("Goal", &["Thing"], &[]);
    assert_eq!(Catalog::default().check(&schema), Ok(()));
}

/// `schema` with a candidate under `operation` declaring `props`, and
/// `implies` when it changes them.
fn with_candidate(
    mut schema: LabelSchema,
    operation: u64,
    implies: Option<&[&str]>,
    props: &[(&str, PropertyType)],
) -> LabelSchema {
    let declared = type_label(&schema.name, implies.unwrap_or_default(), props);
    schema.set_candidate(crate::schema::definition::LabelCandidate {
        properties: declared.properties.clone(),
        mode: schema.mode,
        implies: implies.map(|_| declared.implies().to_vec()),
        operation: crate::index::identity::GenerationId::from_raw(operation),
    });
    schema
}

/// A declaration is checked against what an implied label may become: a
/// property only its candidate declares is required, and an implication only
/// its candidate declares closes a cycle.
#[test]
fn a_candidate_of_an_implied_label_is_checked_too() {
    let thing = type_label("Thing", &[], &[]);
    let gaining = with_candidate(thing.clone(), 1, None, &[("title", PropertyType::String)]);
    let goal = type_label("Goal", &["Thing"], &[]);
    assert!(matches!(
        Catalog::default().with(gaining).check(&goal),
        Err(LabelDeclarationError::ImpliedPropertyMissing { property, .. }) if property == "title"
    ));

    let closing = with_candidate(thing, 1, Some(&["Goal"]), &[]);
    assert_eq!(
        Catalog::default().with(closing).check(&goal),
        Err(LabelDeclarationError::ImpliesItself {
            label: "Goal".into(),
            path: vec!["Thing".into()],
        })
    );
}

/// A pair is compatible only when every combination that can be in force is.
/// The two candidates of one operation come into force together, so each
/// needs to fit only the other's candidate; of two operations either may be
/// first.
#[test]
fn a_direct_implication_holds_under_every_joint_interpretation() {
    let title = [("title", PropertyType::String)];
    let parent = type_label("Thing", &[], &[]);
    let child = type_label("Goal", &["Thing"], &[]);
    let missing = |found: Option<LabelDeclarationError>| {
        matches!(
            found,
            Some(LabelDeclarationError::ImpliedPropertyMissing { .. })
        )
    };
    assert_eq!(direct_implication_conflict(&child, &parent), None);

    // The parent gains a property the child lacks.
    let parent_gains = with_candidate(parent.clone(), 1, None, &title);
    assert!(missing(direct_implication_conflict(&child, &parent_gains)));
    let child_gains = with_candidate(child.clone(), 1, None, &title);
    assert_eq!(
        direct_implication_conflict(&child_gains, &parent_gains),
        None,
        "one operation puts both in force"
    );
    let child_gains_apart = with_candidate(child.clone(), 2, None, &title);
    assert!(
        missing(direct_implication_conflict(
            &child_gains_apart,
            &parent_gains
        )),
        "the parent's operation may finish first"
    );

    // The child only starts to imply the parent with its candidate.
    let titled = type_label("Thing", &[], &title);
    let unrelated = type_label("Goal", &[], &[]);
    assert_eq!(direct_implication_conflict(&unrelated, &titled), None);
    let joining = with_candidate(unrelated, 1, Some(&["Thing"]), &[]);
    assert!(missing(direct_implication_conflict(&joining, &titled)));

    // The child leaves the parent, but only once its candidate is in force.
    let leaving = with_candidate(child, 2, Some(&[]), &[]);
    assert!(missing(direct_implication_conflict(
        &leaving,
        &parent_gains
    )));
    assert_eq!(
        direct_implication_conflict(&type_label("Goal", &[], &[]), &parent_gains),
        None
    );
}

/// Two candidates need one commit only where either alone would leave the
/// pair disagreeing; candidates that fit the other's definition as it is, or
/// labels without an implication between them, are put in force apart.
#[test]
fn candidates_come_together_only_where_either_alone_disagrees() {
    let title = [("title", PropertyType::String)];
    let parent = type_label("Thing", &[], &[]);
    let child = type_label("Goal", &["Thing"], &[]);
    let parent_gains = with_candidate(parent.clone(), 1, None, &title);
    let child_gains = with_candidate(child.clone(), 1, None, &title);
    assert!(!candidates_come_together(&child, &parent));
    assert!(candidates_come_together(&child_gains, &parent_gains));
    assert!(
        !candidates_come_together(&child_gains, &parent),
        "the type may gain a property alone"
    );

    let has_title = type_label("Goal", &["Thing"], &title);
    let gains_more = with_candidate(
        has_title,
        1,
        None,
        &[("title", PropertyType::String), ("due", PropertyType::Int)],
    );
    assert!(
        !candidates_come_together(&gains_more, &parent_gains),
        "the type fits the label's candidate already"
    );

    let unrelated = with_candidate(type_label("Goal", &[], &[]), 1, None, &title);
    assert!(!candidates_come_together(&unrelated, &parent_gains));
}

/// An auxiliary label cannot be directly implied whatever it declares.
#[test]
fn a_direct_implication_of_an_auxiliary_label_conflicts() {
    let child = type_label("Goal", &["Policy"], &[]);
    assert_eq!(
        direct_implication_conflict(&child, &auxiliary("Policy")),
        Some(LabelDeclarationError::ImpliesAuxiliary {
            label: "Goal".into(),
            implied: "Policy".into(),
        })
    );
}

/// IMPLIES is stored sorted and without repeats, so equal declarations are
/// equal definitions.
#[test]
fn implies_is_kept_sorted_and_unique() {
    let schema = type_label("Goal", &["Thing", "Entity", "Thing"], &[]);
    assert_eq!(schema.implies(), ["Entity", "Thing"]);
}
