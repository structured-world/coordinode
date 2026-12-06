use super::*;

/// A package becomes one request with every declaration and its operation.
#[test]
fn a_package_is_one_request() {
    let request = SchemaPackage {
        labels: vec![label(
            "User",
            SchemaMode::Strict,
            vec![property("email", ScalarType::String, true)],
        )],
        constraints: vec![unique("user_email", "User", ["email"])],
        ..SchemaPackage::default()
    }
    .into_proto();
    assert_eq!(request.labels.len(), 1);
    assert_eq!(request.labels[0].schema_mode(), SchemaMode::Strict);
    assert!(request.labels[0].properties[0].required);
    assert_eq!(request.constraints[0].kind(), ConstraintKind::Unique);
    assert_eq!(
        request.constraints[0].target,
        Some(constraint_declaration::Target::Label("User".into()))
    );
    assert!(request.operation.is_none());
}

fn object(name: &str, operation: Option<u64>, readiness: SchemaReadinessState) -> PublishedObject {
    PublishedObject {
        kind: SchemaObjectKind::Constraint,
        name: name.into(),
        disposition: PublicationDisposition::Created,
        revision: 1,
        constraint_state: ConstraintState::Validating,
        operation,
        readiness,
        failure: String::new(),
    }
}

/// The operations of a publication are listed once each, objects already in
/// force adding none.
#[test]
fn a_publication_lists_its_operations_once() {
    use SchemaReadinessState::{Pending, Ready};
    let publication = Publication {
        committed: true,
        objects: vec![
            object("a", Some(4), Pending),
            object("b", Some(4), Pending),
            object("c", None, Ready),
            object("d", Some(2), Pending),
        ],
        receipt: crate::CausalToken::from(7),
    };
    assert_eq!(publication.operations(), vec![4, 2]);
    assert_eq!(publication.object("d").unwrap().operation, Some(2));
}

/// A publication is ready only when every object is; pending and failed
/// objects are listed apart.
#[test]
fn readiness_is_read_per_object() {
    use SchemaReadinessState::{Failed, Pending, Ready};
    let all_ready = Publication {
        committed: false,
        objects: vec![object("a", None, Ready), object("b", Some(1), Ready)],
        receipt: crate::CausalToken::from(1),
    };
    assert!(all_ready.is_ready());
    let mixed = Publication {
        committed: true,
        objects: vec![
            object("a", None, Ready),
            object("b", Some(1), Pending),
            object("c", Some(2), Failed),
        ],
        receipt: crate::CausalToken::from(1),
    };
    assert!(!mixed.is_ready());
    assert_eq!(
        mixed.pending().map(|o| o.name.as_str()).collect::<Vec<_>>(),
        ["b"]
    );
    assert_eq!(
        mixed.failed().map(|o| o.name.as_str()).collect::<Vec<_>>(),
        ["c"]
    );
}

/// A ready wait travels as the protocol's duration; none, as none.
#[test]
fn a_ready_wait_travels_with_the_package() {
    let request = SchemaPackage {
        ready_wait: Some(std::time::Duration::from_secs(2)),
        ..SchemaPackage::default()
    }
    .into_proto();
    assert_eq!(request.ready_wait.map(|w| w.seconds), Some(2));
    assert!(SchemaPackage::default().into_proto().ready_wait.is_none());
}

/// A wait becomes the protocol's duration.
#[test]
fn a_wait_becomes_a_duration() {
    let request = await_request(&[1, 2], std::time::Duration::from_millis(1500));
    let wait = request.wait.unwrap();
    assert_eq!((wait.seconds, wait.nanos), (1, 500_000_000));
}
