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

/// The operations of a publication are listed once each, objects already in
/// force adding none.
#[test]
fn a_publication_lists_its_operations_once() {
    let object = |name: &str, operation| PublishedObject {
        kind: SchemaObjectKind::Constraint,
        name: name.into(),
        disposition: PublicationDisposition::Created,
        revision: 1,
        constraint_state: ConstraintState::Validating,
        operation,
    };
    let publication = Publication {
        committed: true,
        objects: vec![
            object("a", Some(4)),
            object("b", Some(4)),
            object("c", None),
            object("d", Some(2)),
        ],
    };
    assert_eq!(publication.operations(), vec![4, 2]);
    assert_eq!(publication.object("d").unwrap().operation, Some(2));
}

/// A wait becomes the protocol's duration.
#[test]
fn a_wait_becomes_a_duration() {
    let request = await_request(&[1, 2], std::time::Duration::from_millis(1500));
    let wait = request.wait.unwrap();
    assert_eq!((wait.seconds, wait.nanos), (1, 500_000_000));
}
