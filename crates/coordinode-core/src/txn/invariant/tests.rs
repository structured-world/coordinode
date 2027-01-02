//! The schedules the protection exists for.
//!
//! Each test is a pair of attempts that snapshot isolation admits and that
//! together break a condition. They are written as the independent model the
//! acceptance asks for: two claim sets, the question of whether both may be
//! admitted, and the answer the invariant requires. What refuses them at the
//! commit boundary is the guard's job; what makes the refusal correct is
//! here.

use super::*;
use alloc::string::ToString;
use alloc::vec;

const GEN: u64 = 7;

fn node(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

fn incident(id: u64, ty: &str, direction: Direction) -> ClaimScope {
    ClaimScope::Incident {
        node: node(id),
        edge_type: ty.to_string(),
        direction,
    }
}

fn pair(source: u64, target: u64, ty: &str) -> ClaimScope {
    ClaimScope::Pair {
        source: node(source),
        target: node(target),
        edge_type: ty.to_string(),
    }
}

fn set(claims: Vec<Claim>) -> ClaimSet {
    let mut s = ClaimSet::new();
    for c in claims {
        s.insert(c);
    }
    s
}

/// A bound stated by a writer whose writes may move the count either way,
/// which is how a writer states it before the commit reads its writes.
fn at_most_one() -> ClaimPredicate {
    bounded(CardinalityBound::AtMostOne, CountTrend::Changes)
}

fn at_least_one() -> ClaimPredicate {
    bounded(CardinalityBound::AtLeastOne, CountTrend::Changes)
}

fn bounded(bound: CardinalityBound, trend: CountTrend) -> ClaimPredicate {
    ClaimPredicate::CardinalityBound {
        measure: CardinalityMeasure::EdgeInstances,
        bound,
        trend,
    }
}

/// Each bound admits exactly the counts its name says, at the edges of its
/// range and beyond.
#[test]
fn a_bound_admits_exactly_its_counts() {
    use CardinalityBound::*;
    for (bound, admitted) in [
        (AtMostOne, [true, true, false, false]),
        (ExactlyOne, [false, true, false, false]),
        (AtLeastOne, [false, true, true, true]),
    ] {
        for (count, expected) in [0, 1, 2, u64::MAX].into_iter().zip(admitted) {
            assert_eq!(bound.admits(count), expected, "{bound:?} at {count}");
        }
    }
}

/// Erasing every instance of a pair, and with the last one its adjacency,
/// against writing a new instance into it: the erase enumerated the instances
/// without the new one, so admitting both leaves an instance no adjacency
/// reaches.
#[test]
fn erasing_a_pair_and_writing_an_instance_into_it_cannot_both_be_admitted() {
    let erase = set(vec![Claim::new(
        pair(1, 2, "AT"),
        ClaimPredicate::PairInstancesComplete,
        GEN,
    )]);
    let write = set(vec![Claim::new(
        pair(1, 2, "AT"),
        ClaimPredicate::PairInstanceWritten,
        GEN,
    )]);
    assert!(!erase.compatible_with(&write));
    assert!(!write.compatible_with(&erase));
}

/// Two writers of instances into one pair do not depend on each other, and
/// two erasers of it agree on what they leave, so neither pair queues.
#[test]
fn writers_of_one_pair_and_erasers_of_one_pair_coexist() {
    let written = Claim::new(pair(1, 2, "AT"), ClaimPredicate::PairInstanceWritten, GEN);
    assert!(set(vec![written.clone()]).compatible_with(&set(vec![written])));
    let erased = Claim::new(pair(1, 2, "AT"), ClaimPredicate::PairInstancesComplete, GEN);
    assert!(set(vec![erased.clone()]).compatible_with(&set(vec![erased])));
}

/// A writer of an instance breaks the absence a MERGE built its creation on;
/// it does not break an observation of presence.
#[test]
fn an_instance_write_breaks_an_observed_absence_only() {
    let write = set(vec![Claim::new(
        pair(1, 2, "AT"),
        ClaimPredicate::PairInstanceWritten,
        GEN,
    )]);
    let absent = set(vec![Claim::new(
        pair(1, 2, "AT"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);
    let present = set(vec![Claim::new(
        pair(1, 2, "AT"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Present,
        },
        GEN,
    )]);
    assert!(!write.compatible_with(&absent));
    assert!(write.compatible_with(&present));
}

/// Referencing a node and changing the membership of one of its pairs are
/// separate conditions. If they were not, every edge written to a popular
/// node would queue behind every other pair change on it.
#[test]
fn an_endpoint_reference_does_not_conflict_with_pair_membership_on_it() {
    let alive = set(vec![Claim::new(
        ClaimScope::Node(node(1)),
        ClaimPredicate::EndpointAlive,
        GEN,
    )]);
    for predicate in [
        ClaimPredicate::PairInstanceWritten,
        ClaimPredicate::PairInstancesComplete,
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
    ] {
        let membership = set(vec![Claim::new(pair(1, 3, "AT"), predicate, GEN)]);
        assert!(alive.compatible_with(&membership));
        assert!(membership.compatible_with(&alive));
    }
}

/// Destroying a node still excludes every pair change on it: the pair's
/// endpoint is what is going away.
#[test]
fn destroying_a_node_excludes_writing_an_instance_of_its_pair() {
    let destroyed = set(vec![Claim::new(
        ClaimScope::Node(node(1)),
        ClaimPredicate::EndpointDestroyed,
        GEN,
    )]);
    let write = set(vec![Claim::new(
        pair(3, 1, "AT"),
        ClaimPredicate::PairInstanceWritten,
        GEN,
    )]);
    assert!(!destroyed.compatible_with(&write));
}

/// An enumeration of the incident set is changed by erasing a pair inside it,
/// as it is by writing an instance into one; a bound over it is changed by
/// whichever of the two moves the count toward breaking it: a written
/// instance toward an upper bound, an erase toward a lower one.
#[test]
fn pair_changes_reach_the_incident_claims_of_both_ends() {
    for (predicate, breakable) in [
        (ClaimPredicate::PairInstanceWritten, at_most_one()),
        (ClaimPredicate::PairInstancesComplete, at_least_one()),
    ] {
        let change = set(vec![Claim::new(pair(1, 2, "AT"), predicate, GEN)]);
        let scan = set(vec![Claim::new(
            incident(2, "AT", Direction::Incoming),
            ClaimPredicate::IncidentSetComplete,
            GEN,
        )]);
        let bound = set(vec![Claim::new(
            incident(1, "AT", Direction::Outgoing),
            breakable,
            GEN,
        )]);
        assert!(!change.compatible_with(&scan));
        assert!(!change.compatible_with(&bound));
    }
}

/// Two additions under an at-most-one bound. Each sees zero edges and each is
/// admissible alone; together they are two.
#[test]
fn add_add_under_an_upper_bound_cannot_both_be_admitted() {
    let scope = incident(1, "OWNS", Direction::Outgoing);
    let first = set(vec![Claim::new(scope.clone(), at_most_one(), GEN)]);
    let second = set(vec![Claim::new(scope, at_most_one(), GEN)]);

    assert!(
        !first.compatible_with(&second),
        "two additions decide the same bound and only one can be right about the post-state"
    );
    assert!(
        first.first_conflict(&second).is_some(),
        "and the pair is nameable"
    );
}

/// Two removals under an at-least-one bound. Each sees two edges and leaves
/// one; together they leave none.
#[test]
fn remove_remove_under_a_lower_bound_cannot_both_be_admitted() {
    let scope = incident(1, "MEMBER_OF", Direction::Outgoing);
    let first = set(vec![Claim::new(scope.clone(), at_least_one(), GEN)]);
    let second = set(vec![Claim::new(scope, at_least_one(), GEN)]);

    assert!(!first.compatible_with(&second));
}

/// A node deleted while another attempt attaches an edge to it, in both
/// orders. Neither order may admit both.
#[test]
fn an_endpoint_delete_excludes_a_reference_in_either_order() {
    let scope = ClaimScope::Node(node(42));
    let deleter = set(vec![Claim::new(
        scope.clone(),
        ClaimPredicate::EndpointDestroyed,
        GEN,
    )]);
    let referencer = set(vec![Claim::new(scope, ClaimPredicate::EndpointAlive, GEN)]);

    assert!(!deleter.compatible_with(&referencer), "delete then add");
    assert!(!referencer.compatible_with(&deleter), "add then delete");
}

/// The case that must stay cheap: two attempts that both reference a node
/// without destroying it. If these excluded each other, every addition to a
/// popular node would queue behind every other.
#[test]
fn independent_references_to_one_node_are_compatible() {
    let scope = ClaimScope::Node(node(42));
    let first = set(vec![Claim::new(
        scope.clone(),
        ClaimPredicate::EndpointAlive,
        GEN,
    )]);
    let second = set(vec![Claim::new(scope, ClaimPredicate::EndpointAlive, GEN)]);

    assert!(
        first.compatible_with(&second),
        "independent references must not exclusively rewrite one shared record"
    );
}

/// Erasing the last qualifying row of a pair while another attempt inserts
/// into it. The removal's result depends on the pair being adjacent and the
/// insertion's on it not being.
#[test]
fn erasing_the_last_row_cannot_race_an_insertion_into_the_same_pair() {
    let scope = pair(1, 2, "TAGGED");
    let eraser = set(vec![Claim::new(
        scope.clone(),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Present,
        },
        GEN,
    )]);
    let inserter = set(vec![Claim::new(
        scope,
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);

    assert!(!eraser.compatible_with(&inserter));
}

/// Two attempts inserting the same edge agree about the pair and both leave
/// it present, so they must not queue behind each other. Writing an edge
/// twice is the ordinary idempotent case, not a conflict.
#[test]
fn two_insertions_of_one_edge_agree_and_coexist() {
    let scope = pair(1, 2, "TAGGED");
    let observed_absent = || {
        set(vec![Claim::new(
            scope.clone(),
            ClaimPredicate::PairAdjacency {
                observed: Adjacency::Absent,
            },
            GEN,
        )])
    };

    assert!(
        observed_absent().compatible_with(&observed_absent()),
        "the same observation of one pair is agreement, not contention"
    );

    // Two removals likewise agree: both saw the edge and both leave it gone.
    let observed_present = || {
        set(vec![Claim::new(
            scope.clone(),
            ClaimPredicate::PairAdjacency {
                observed: Adjacency::Present,
            },
            GEN,
        )])
    };
    assert!(observed_present().compatible_with(&observed_present()));

    // Only a disagreement is a conflict.
    assert!(!observed_absent().compatible_with(&observed_present()));
}

/// Insertions into different pairs are independent of each other, and both
/// still meet a bound declared on the vertex they share.
#[test]
fn insertions_into_different_pairs_are_independent_but_share_the_bound() {
    let first_pair = set(vec![Claim::new(
        pair(1, 2, "TAGGED"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);
    let second_pair = set(vec![Claim::new(
        pair(1, 3, "TAGGED"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);
    assert!(
        first_pair.compatible_with(&second_pair),
        "different pairs do not decide each other"
    );

    // The same two insertions against a bound on the vertex they share are
    // not independent: each edge is counted by it.
    let bound = set(vec![Claim::new(
        incident(1, "TAGGED", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);
    assert!(
        !first_pair.compatible_with(&bound),
        "an insertion is counted by a bound on its source"
    );
}

/// A scan that enumerated the incident set against an insertion into it: the
/// member the scan never saw is exactly what the claim protects.
#[test]
fn a_completed_scan_excludes_an_insertion_it_never_saw() {
    let scanner = set(vec![Claim::new(
        incident(1, "OWNS", Direction::Outgoing),
        ClaimPredicate::IncidentSetComplete,
        GEN,
    )]);
    let inserter = set(vec![Claim::new(
        pair(1, 9, "OWNS"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);

    assert!(
        !scanner.compatible_with(&inserter),
        "a scan's completeness is invalidated by a member added after it"
    );
}

/// A conditional cleanup against a renewal of the same record. The cleanup
/// evaluated its condition against a version the renewal moves.
#[test]
fn a_cleanup_condition_excludes_a_renewal_of_the_record_it_observed() {
    let key = ClaimScope::Record(b"node:00:0000002a".to_vec());
    let cleanup = set(vec![Claim::new(
        key.clone(),
        ClaimPredicate::CleanupCondition {
            observed_version: 11,
        },
        GEN,
    )]);
    let renewal = set(vec![Claim::new(
        key,
        ClaimPredicate::CleanupCondition {
            observed_version: 12,
        },
        GEN,
    )]);

    assert!(!cleanup.compatible_with(&renewal));
}

/// A predicate evaluated under one schema generation is not evidence about
/// another, so activation of a constraint excludes work that never saw it.
#[test]
fn a_predicate_evaluated_under_another_generation_is_not_evidence() {
    let scope = incident(1, "OWNS", Direction::Outgoing);
    let before = set(vec![Claim::new(scope.clone(), at_most_one(), GEN)]);
    let after = set(vec![Claim::new(scope, at_most_one(), GEN + 1)]);

    assert!(
        !before.compatible_with(&after),
        "a constraint activated in between changes what the same shape means"
    );
}

/// A node and its mandatory edge created in one attempt is a valid final
/// state: the intermediate absence of the edge is not a violation, and the
/// claims of one attempt are never asked about each other.
#[test]
fn a_node_and_its_mandatory_edge_in_one_attempt_are_one_post_state() {
    let attempt = set(vec![
        Claim::new(
            ClaimScope::Node(node(5)),
            ClaimPredicate::EndpointAlive,
            GEN,
        ),
        Claim::new(
            incident(5, "BELONGS_TO", Direction::Outgoing),
            at_least_one(),
            GEN,
        ),
    ]);

    // Composition keeps both, because the footprint of one is not the other.
    assert_eq!(attempt.len(), 2);

    // An unrelated attempt elsewhere is not disturbed by either.
    let elsewhere = set(vec![Claim::new(
        ClaimScope::Node(node(6)),
        ClaimPredicate::EndpointAlive,
        GEN,
    )]);
    assert!(attempt.compatible_with(&elsewhere));
}

/// The two measures answer different questions, so a claim for one is not a
/// claim for the other, and an overlap of scopes still refuses.
#[test]
fn the_two_cardinality_measures_do_not_stand_in_for_each_other() {
    let scope = incident(1, "TAGGED", Direction::Outgoing);
    let instances = set(vec![Claim::new(
        scope.clone(),
        ClaimPredicate::CardinalityBound {
            measure: CardinalityMeasure::EdgeInstances,
            bound: CardinalityBound::AtMostOne,
            trend: CountTrend::Changes,
        },
        GEN,
    )]);
    let neighbours = set(vec![Claim::new(
        scope,
        ClaimPredicate::CardinalityBound {
            measure: CardinalityMeasure::DistinctNeighbours,
            bound: CardinalityBound::AtMostOne,
            trend: CountTrend::Changes,
        },
        GEN,
    )]);

    assert!(
        !instances.compatible_with(&neighbours),
        "one measure's proof cannot serve the other"
    );
}

/// Unrelated scopes never meet, which is what lets the rest of the graph
/// proceed while one vertex is contended.
#[test]
fn unrelated_scopes_do_not_conflict() {
    let here = set(vec![Claim::new(
        incident(1, "OWNS", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);
    let there = set(vec![Claim::new(
        incident(2, "OWNS", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);
    let other_type = set(vec![Claim::new(
        incident(1, "LIKES", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);
    let other_direction = set(vec![Claim::new(
        incident(1, "OWNS", Direction::Incoming),
        at_most_one(),
        GEN,
    )]);

    assert!(here.compatible_with(&there), "different nodes");
    assert!(here.compatible_with(&other_type), "different edge types");
    assert!(
        here.compatible_with(&other_direction),
        "different directions of one node"
    );
}

/// Destroying a node reaches the edges incident to it and the pairs it is an
/// endpoint of, not only claims that name the node itself.
#[test]
fn destroying_a_node_reaches_its_incident_scopes() {
    let deleter = set(vec![Claim::new(
        ClaimScope::Node(node(1)),
        ClaimPredicate::EndpointDestroyed,
        GEN,
    )]);
    let bound = set(vec![Claim::new(
        incident(1, "OWNS", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);
    let as_source = set(vec![Claim::new(
        pair(1, 2, "OWNS"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);
    let as_target = set(vec![Claim::new(
        pair(2, 1, "OWNS"),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    )]);

    assert!(!deleter.compatible_with(&bound));
    assert!(!deleter.compatible_with(&as_source));
    assert!(!deleter.compatible_with(&as_target));
}

/// An empty set conflicts with nothing: a read-only attempt holds no claims
/// and blocks nobody.
#[test]
fn an_attempt_with_no_claims_blocks_nothing() {
    let empty = ClaimSet::new();
    let busy = set(vec![Claim::new(
        incident(1, "OWNS", Direction::Outgoing),
        at_most_one(),
        GEN,
    )]);

    assert!(empty.is_empty());
    assert!(empty.compatible_with(&busy));
    assert!(busy.compatible_with(&empty));
    assert!(empty.first_conflict(&busy).is_none());
}

fn label_schema(name: &str, predicate: ClaimPredicate) -> ClaimSet {
    label_schema_in(1, name, predicate)
}

fn label_schema_in(namespace: u64, name: &str, predicate: ClaimPredicate) -> ClaimSet {
    set(vec![Claim::new(
        ClaimScope::LabelSchema {
            namespace: crate::namespace::NamespaceId::from_raw(namespace),
            label: name.to_string(),
        },
        predicate,
        GEN,
    )])
}

/// A label's schema belongs to its namespace: a publication or activation
/// of a label in one namespace excludes the writers of that label there and
/// coexists with writers of a label of the same name in another.
#[test]
fn label_schemas_of_one_name_in_two_namespaces_are_apart() {
    let publication = label_schema_in(2, "Doc", ClaimPredicate::CandidatePublished { revision: 1 });
    let activation = label_schema_in(2, "Doc", ClaimPredicate::SchemaActivated { revision: 1 });
    let other = label_schema_in(1, "Doc", ClaimPredicate::SchemaRead { revision: 3 });
    let same = label_schema_in(2, "Doc", ClaimPredicate::SchemaRead { revision: 0 });
    assert!(publication.compatible_with(&other));
    assert!(other.compatible_with(&activation));
    assert!(!publication.compatible_with(&same));
    assert!(!same.compatible_with(&activation));
}

/// Types declared over one label do not depend on each other, whichever
/// catalog generation each read; a reader of the label's implying types
/// excludes them, in its namespace and for its label only. No writer of nodes
/// is kept apart from either.
#[test]
fn a_type_joining_an_implied_label_excludes_only_readers_of_its_set() {
    let of = |namespace: u64, label: u32, predicate, generation| {
        set(vec![Claim::new(
            ClaimScope::ImplyingTypes {
                namespace: crate::namespace::NamespaceId::from_raw(namespace),
                label: crate::schema::label_id::LabelId::new(label).unwrap(),
            },
            predicate,
            generation,
        )])
    };
    let joins = of(1, 7, ClaimPredicate::ImplicationChanged, GEN);
    let read = of(1, 7, ClaimPredicate::ImplyingTypesComplete, GEN);

    assert!(joins.compatible_with(&joins));
    assert!(joins.compatible_with(&of(1, 7, ClaimPredicate::ImplicationChanged, GEN + 1)));
    assert!(read.compatible_with(&of(1, 7, ClaimPredicate::ImplyingTypesComplete, GEN + 1)));
    assert!(!joins.compatible_with(&read));
    assert!(!read.compatible_with(&joins));
    assert!(!read.compatible_with(&of(1, 7, ClaimPredicate::ImplicationChanged, GEN + 1)));

    assert!(read.compatible_with(&of(1, 8, ClaimPredicate::ImplicationChanged, GEN)));
    assert!(read.compatible_with(&of(2, 7, ClaimPredicate::ImplicationChanged, GEN)));
    let writer = label_schema("Doc", ClaimPredicate::SchemaRead { revision: 3 });
    assert!(read.compatible_with(&writer) && joins.compatible_with(&writer));
}

/// Two attempts taking one unique value, or two values, are not kept apart
/// by the registry.
#[test]
fn two_holders_of_one_unique_value_are_left_to_its_entry_key() {
    let holder = |id: u64, tuple: &[u8]| {
        Claim::new(
            ClaimScope::UniqueValue {
                generation: crate::index::identity::GenerationId::from_raw(2),
                tuple: tuple.to_vec(),
            },
            ClaimPredicate::UniqueHolder {
                node: node(id),
                uncovered: None,
                timeline: None,
            },
            GEN,
        )
    };
    // Both write the value's entry key, and the commit that lands second is
    // refused there with the holder to name; the registry adds nothing.
    assert!(holder(1, b"a").compatible_with(&holder(2, b"a")));
    assert!(holder(1, b"a").compatible_with(&holder(2, b"b")));
}

/// Writers of one label do not queue behind each other, whichever revision
/// each of them read.
#[test]
fn writers_under_one_label_schema_coexist() {
    let a = label_schema("Doc", ClaimPredicate::SchemaRead { revision: 3 });
    let b = label_schema("Doc", ClaimPredicate::SchemaRead { revision: 3 });
    let stale = label_schema("Doc", ClaimPredicate::SchemaRead { revision: 2 });
    assert!(a.compatible_with(&b));
    assert!(a.compatible_with(&stale));
}

/// An activation and a write validated under the schema it replaces cannot
/// both land: the activation's check of the stored nodes would miss the
/// write, and the write was admitted by a rule no longer in force. Stated
/// both ways, since either can arrive first.
#[test]
fn an_activation_excludes_writers_of_its_label() {
    let ddl = label_schema("Doc", ClaimPredicate::SchemaActivated { revision: 4 });
    let writer = label_schema("Doc", ClaimPredicate::SchemaRead { revision: 3 });
    assert!(!ddl.compatible_with(&writer));
    assert!(!writer.compatible_with(&ddl));
}

/// A search for a cycle keeps every change of the definitions it read out,
/// whatever catalog generation the change was made under, and neither another
/// search nor a writer of the label's nodes.
/// Bug prevented: two attempts each closing half of a cycle both landing.
#[test]
fn a_search_for_a_cycle_excludes_changes_of_what_it_read() {
    let read = ClaimPredicate::ImplicationsRead {
        id: crate::schema::label_id::LabelId::new(7),
        revision: 3,
    };
    let search = label_schema("Doc", read.clone());
    for change in [
        ClaimPredicate::SchemaActivated { revision: 4 },
        ClaimPredicate::CandidatePublished { revision: 4 },
    ] {
        for generation in [GEN, GEN + 1] {
            let change = set(vec![Claim::new(
                ClaimScope::LabelSchema {
                    namespace: crate::namespace::NamespaceId::from_raw(1),
                    label: "Doc".to_string(),
                },
                change.clone(),
                generation,
            )]);
            let search = label_schema_in(1, "Doc", read.clone());
            assert!(!search.compatible_with(&change), "{change:?}");
            assert!(!change.compatible_with(&search), "{change:?}");
            assert!(change.compatible_with(&label_schema_in(1, "Other", read.clone())));
        }
    }
    for beside in [
        read.clone(),
        ClaimPredicate::SchemaRead { revision: 2 },
        ClaimPredicate::CandidateAdmits { revision: 3 },
    ] {
        let beside = label_schema("Doc", beside);
        assert!(search.compatible_with(&beside), "{beside:?}");
        assert!(beside.compatible_with(&search), "{beside:?}");
    }
}

/// A scope is covered by a claim on it, whatever that claim asserts, and by
/// none on another scope.
#[test]
fn a_scope_is_covered_by_any_claim_on_it() {
    let held = label_schema_in(1, "Doc", ClaimPredicate::SchemaRead { revision: 3 });
    let scope = |namespace, label: &str| ClaimScope::LabelSchema {
        namespace: crate::namespace::NamespaceId::from_raw(namespace),
        label: label.to_string(),
    };
    assert!(held.covers(&scope(1, "Doc")));
    assert!(!held.covers(&scope(2, "Doc")));
    assert!(!held.covers(&scope(1, "User")));
    assert!(!ClaimSet::new().covers(&scope(1, "Doc")));
}

/// Two activations of one label cannot both become its schema.
#[test]
fn two_activations_of_one_label_conflict() {
    let a = label_schema("Doc", ClaimPredicate::SchemaActivated { revision: 4 });
    let b = label_schema("Doc", ClaimPredicate::SchemaActivated { revision: 4 });
    assert!(!a.compatible_with(&b));
}

/// A schema change of one label leaves writers of every other label alone.
#[test]
fn an_activation_leaves_other_labels_alone() {
    let ddl = label_schema("Doc", ClaimPredicate::SchemaActivated { revision: 4 });
    let other = label_schema("User", ClaimPredicate::SchemaRead { revision: 1 });
    assert!(ddl.compatible_with(&other));
}

/// The same condition stated twice by two statements of one attempt is one
/// condition, so a long statement chain does not inflate the guard budget.
#[test]
fn a_repeated_claim_is_stored_once() {
    let claim = Claim::new(incident(1, "OWNS", Direction::Outgoing), at_most_one(), GEN);
    let mut s = ClaimSet::new();
    s.insert(claim.clone());
    s.insert(claim.clone());
    s.insert(claim);
    assert_eq!(s.len(), 1);
}

/// Two counts of one pair cannot be decided together: both would take the
/// pair's transition from the same state before them, so two first
/// instances would both count the neighbour joining.
#[test]
fn two_counts_of_one_pair_conflict() {
    let a = Claim::new(pair(1, 2, "OWNS"), counted(CountTrend::Grows), GEN);
    let b = Claim::new(pair(1, 2, "OWNS"), counted(CountTrend::Grows), GEN);
    assert!(!a.compatible_with(&b), "even two additions");
}

fn counted(trend: CountTrend) -> ClaimPredicate {
    ClaimPredicate::PairCounted { trend }
}

/// Counts of different pairs, even of one node, are independent: what keeps
/// a popular node's additions parallel is that only the same pair queues.
#[test]
fn counts_of_different_pairs_do_not_queue() {
    let a = Claim::new(pair(1, 2, "OWNS"), counted(CountTrend::Changes), GEN);
    let b = Claim::new(pair(1, 3, "OWNS"), counted(CountTrend::Changes), GEN);
    let reference = Claim::new(
        ClaimScope::Node(node(1)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    assert!(a.compatible_with(&b));
    assert!(a.compatible_with(&reference));
}

/// A count of a pair changes what a bound over either endpoint's scope and
/// an enumeration of it read, and a node's destruction takes the pair, so
/// each of those excludes it; the pair's own instance claims are decided by
/// themselves.
#[test]
fn a_counted_pair_meets_the_bounds_and_scans_over_it() {
    let counted = Claim::new(pair(1, 2, "OWNS"), counted(CountTrend::Changes), GEN);
    let bound = Claim::new(incident(2, "OWNS", Direction::Incoming), at_most_one(), GEN);
    let scan = Claim::new(
        incident(1, "OWNS", Direction::Outgoing),
        ClaimPredicate::IncidentSetComplete,
        GEN,
    );
    let destroyed = Claim::new(
        ClaimScope::Node(node(2)),
        ClaimPredicate::EndpointDestroyed,
        GEN,
    );
    let written = Claim::new(pair(1, 2, "OWNS"), ClaimPredicate::PairInstanceWritten, GEN);
    assert!(!counted.compatible_with(&bound));
    assert!(!counted.compatible_with(&scan));
    assert!(!counted.compatible_with(&destroyed));
    assert!(counted.compatible_with(&written));
}

/// Bounds over one scope coexist exactly when neither attempt's writes can
/// move the count past the other's bound: additions under lower bounds,
/// removals under upper bounds. Every other pairing excludes, including an
/// addition beside a removal, any exact bound moved, and writes that may move
/// the count either way.
#[test]
fn bounds_coexist_only_when_neither_side_can_break_the_other() {
    use CardinalityBound::{AtLeastOne, AtMostOne, ExactlyOne};
    use CountTrend::{Changes, Grows, Shrinks, Unchanged};

    let scope = || incident(1, "OWNS", Direction::Outgoing);
    let claim = |bound, trend| Claim::new(scope(), bounded(bound, trend), GEN);
    let cases = [
        ((AtLeastOne, Grows), (AtLeastOne, Grows), true),
        // A removal can break the adder's lower bound: it is decided apart
        // only when neither side can break the other's.
        ((AtLeastOne, Grows), (AtLeastOne, Shrinks), false),
        ((AtLeastOne, Shrinks), (AtLeastOne, Shrinks), false),
        ((AtMostOne, Shrinks), (AtMostOne, Shrinks), true),
        ((AtMostOne, Shrinks), (AtMostOne, Grows), false),
        ((AtLeastOne, Unchanged), (AtMostOne, Unchanged), true),
        ((AtMostOne, Grows), (AtMostOne, Grows), false),
        ((AtLeastOne, Grows), (AtMostOne, Grows), false),
        ((AtLeastOne, Shrinks), (AtMostOne, Shrinks), false),
        ((ExactlyOne, Grows), (ExactlyOne, Grows), false),
        ((ExactlyOne, Unchanged), (ExactlyOne, Unchanged), true),
        ((AtLeastOne, Changes), (AtLeastOne, Grows), false),
    ];
    for ((b1, t1), (b2, t2), expected) in cases {
        let (a, b) = (claim(b1, t1), claim(b2, t2));
        assert_eq!(
            a.compatible_with(&b),
            expected,
            "{b1:?}/{t1:?} vs {b2:?}/{t2:?}"
        );
        assert_eq!(b.compatible_with(&a), expected, "symmetric");
    }
}

/// A pair change meets a bound over its endpoint's scope the same way: an
/// added instance cannot break a lower bound, an erase cannot break an upper
/// one, and a change either way can break any.
#[test]
fn a_pair_change_meets_a_bound_by_its_direction() {
    let bound = |b| {
        Claim::new(
            incident(1, "OWNS", Direction::Outgoing),
            bounded(b, CountTrend::Changes),
            GEN,
        )
    };
    let on_pair = |p| Claim::new(pair(1, 2, "OWNS"), p, GEN);

    assert!(
        on_pair(counted(CountTrend::Grows)).compatible_with(&bound(CardinalityBound::AtLeastOne))
    );
    assert!(
        !on_pair(counted(CountTrend::Grows)).compatible_with(&bound(CardinalityBound::AtMostOne))
    );
    assert!(
        on_pair(counted(CountTrend::Shrinks)).compatible_with(&bound(CardinalityBound::AtMostOne))
    );
    assert!(
        !on_pair(counted(CountTrend::Changes))
            .compatible_with(&bound(CardinalityBound::AtLeastOne))
    );
    assert!(
        on_pair(ClaimPredicate::PairInstanceWritten)
            .compatible_with(&bound(CardinalityBound::AtLeastOne))
    );
    assert!(
        !on_pair(ClaimPredicate::PairInstanceWritten)
            .compatible_with(&bound(CardinalityBound::ExactlyOne))
    );
    assert!(
        on_pair(ClaimPredicate::PairInstancesComplete)
            .compatible_with(&bound(CardinalityBound::AtMostOne))
    );
    assert!(
        !on_pair(ClaimPredicate::PairInstancesComplete)
            .compatible_with(&bound(CardinalityBound::AtLeastOne))
    );
}

/// A claim stated twice is held once, one stated over the same scope with
/// another predicate or revision is held beside it, and claims made room for
/// grow nothing as they are stated: what the room was charged for is all
/// they take.
#[test]
fn a_claim_set_keeps_one_of_each_and_grows_only_into_its_room() {
    let unique = |value: &[u8], holder: u64, revision: u64| {
        Claim::new(
            ClaimScope::UniqueValue {
                generation: GenerationId::from_raw(3),
                tuple: value.to_vec(),
            },
            ClaimPredicate::UniqueHolder {
                node: node(holder),
                uncovered: None,
                timeline: None,
            },
            revision,
        )
    };
    let mut claims = ClaimSet::new();
    assert!(claims.room_for(1000) >= 1000 * core::mem::size_of::<Claim>());
    claims.reserve(1000);
    let (slots, table) = (claims.claims.capacity(), claims.by_scope.capacity());
    for n in 0..998u32 {
        claims.insert(unique(&n.to_be_bytes(), 1, GEN));
        claims.insert(unique(&n.to_be_bytes(), 1, GEN));
    }
    claims.insert(unique(b"x", 2, GEN));
    claims.insert(unique(b"x", 2, GEN + 1));
    assert_eq!(claims.len(), 1000);
    assert_eq!(claims.claims.capacity(), slots, "the claims grew");
    assert_eq!(claims.by_scope.capacity(), table, "the index grew");
    assert_eq!(claims.room_for(0), 0);
}

/// A claim on a label's definition is found by the namespace and the name it
/// is of, with nothing built of them, and no other claim is taken for it: one
/// that differs in any part, or one whose key merely falls together with it.
#[test]
fn a_claim_on_a_label_schema_is_found_from_its_parts() {
    use crate::namespace::NamespaceId;
    let (here, there) = (NamespaceId::from_raw(1), NamespaceId::from_raw(2));
    let read = |revision| ClaimPredicate::SchemaRead { revision };
    let mut claims = ClaimSet::new();
    assert!(!claims.holds_label_schema(here, "Thing", &read(1), GEN));
    let scope = ClaimScope::LabelSchema {
        namespace: here,
        label: "Thing".into(),
    };
    claims.insert(Claim::new(scope, read(1), GEN));
    assert!(claims.holds_label_schema(here, "Thing", &read(1), GEN));
    for (what, held) in [
        (
            "a namespace",
            claims.holds_label_schema(there, "Thing", &read(1), GEN),
        ),
        (
            "a label",
            claims.holds_label_schema(here, "Other", &read(1), GEN),
        ),
        (
            "a revision",
            claims.holds_label_schema(here, "Thing", &read(2), GEN),
        ),
        (
            "a predicate",
            claims.holds_label_schema(
                here,
                "Thing",
                &ClaimPredicate::CandidateAdmits { revision: 1 },
                GEN,
            ),
        ),
        (
            "a generation",
            claims.holds_label_schema(here, "Thing", &read(1), GEN + 1),
        ),
    ] {
        assert!(!held, "another one of {what}");
    }

    // Another label whose key is the same is told apart by its name.
    let slots = claims.by_scope[&label_schema_key(here, "Thing")].clone();
    let collides = label_schema_key(here, "Other");
    claims.by_scope.insert(collides, slots);
    assert!(!claims.holds_label_schema(here, "Other", &read(1), GEN));
}

/// Two attempts creating a match of one pattern each did not find exclude each
/// other; one of another pattern, or of the same pattern in another
/// namespace, is no concern of theirs.
#[test]
fn a_match_found_or_created_is_claimed_by_its_pattern_in_its_namespace() {
    use crate::namespace::NamespaceId;

    let created = |namespace, pattern: &[u8]| {
        set(vec![Claim::new(
            ClaimScope::SoughtMatch {
                namespace: NamespaceId::from_raw(namespace),
                pattern: pattern.to_vec(),
            },
            ClaimPredicate::FoundOrCreated,
            GEN,
        )])
    };
    let conflicts = |other: ClaimSet| created(1, b"a").first_conflict(&other).is_some();
    assert!(conflicts(created(1, b"a")));
    assert!(!conflicts(created(1, b"b")));
    assert!(!conflicts(created(2, b"a")));
}

/// Restating predicates in place keeps one of each: two bounds over one
/// scope stated with different trends become one claim once both are given
/// the trend the writes show, the first stated stays, and the set still
/// finds a claim stated after that by its position, with no copy made.
#[test]
fn restating_in_place_keeps_one_of_each() {
    let scope = incident(1, "OWNS", Direction::Outgoing);
    let mut claims = set(vec![
        Claim::new(
            scope.clone(),
            bounded(CardinalityBound::AtMostOne, CountTrend::Grows),
            GEN,
        ),
        Claim::new(pair(1, 2, "OWNS"), ClaimPredicate::PairInstanceWritten, GEN),
        Claim::new(
            scope.clone(),
            bounded(CardinalityBound::AtMostOne, CountTrend::Shrinks),
            GEN,
        ),
    ]);
    let slots = claims.claims.capacity();
    claims.restate(|_, predicate| {
        if let ClaimPredicate::CardinalityBound { trend, .. } = predicate {
            *trend = CountTrend::Changes;
        }
    });
    assert_eq!(
        claims.claims(),
        [
            Claim::new(scope.clone(), at_most_one(), GEN),
            Claim::new(pair(1, 2, "OWNS"), ClaimPredicate::PairInstanceWritten, GEN),
        ]
    );
    assert_eq!(claims.claims.capacity(), slots, "restated in place");
    assert!(!claims.insert(Claim::new(scope, at_most_one(), GEN)));
    assert!(!claims.insert(Claim::new(
        pair(1, 2, "OWNS"),
        ClaimPredicate::PairInstanceWritten,
        GEN
    )));
}
