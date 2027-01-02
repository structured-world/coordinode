use super::*;
use crate::planner::logical::LogicalOp;

/// The engine must retain the grantee, namespace and role without resolving
/// permissions from syntax or leaking principal names into the fingerprint.
#[test]
fn access_operands_are_lowered_by_the_database() {
    use coordinode_core::access::{NamespaceRole, PrincipalId};
    use coordinode_core::txn::proposal::{AccessChange, GranteeName};
    let frontend = CypherFrontend::new();
    let parsed = frontend
        .parse("GRANT writer ON NAMESPACE shared TO PRINCIPAL 'reporter' IN 'staff'")
        .expect("grant");
    assert!(parsed.writes.clauses);
    assert!(!parsed.canonical.contains("reporter"));
    let LogicalOp::Access(change) = parsed.plan.root else {
        panic!("expected access operation")
    };
    assert_eq!(
        change,
        AccessChange::Grant {
            namespace: "shared".into(),
            grantee: GranteeName::Principal(
                PrincipalId::new("reporter", "staff").expect("principal")
            ),
            role: NamespaceRole::Writer,
        }
    );
    let too_long = "x".repeat(coordinode_core::access::MAX_PRINCIPAL_PART_BYTES + 1);
    assert!(matches!(
        frontend.parse(&format!(
            "GRANT writer ON NAMESPACE shared TO PRINCIPAL '{too_long}' IN 'staff'"
        )),
        Err(FrontendError::Parse(_))
    ));
}

/// A codec setting must survive lowering, including an explicit false
/// and a default level selected by the database's own codec contract.
#[test]
fn namespace_settings_match_engine_values() {
    use coordinode_core::namespace::{NamespaceStorage, StorageSetting};
    let parsed = CypherFrontend::new()
        .parse("CREATE NAMESPACE n WITH (compression: 'zstd', cold_compression: 'zstd:9', dictionaries: false)")
        .expect("namespace");
    let LogicalOp::CreateNamespace { storage, .. } = parsed.plan.root else {
        panic!("expected namespace")
    };
    assert_eq!(
        storage,
        NamespaceStorage::from_settings([
            ("compression", StorageSetting::Text("zstd")),
            ("cold_compression", StorageSetting::Text("zstd:9")),
            ("dictionaries", StorageSetting::Bool(false)),
        ])
        .expect("engine settings")
    );
}

/// A hint applies to its own consistency domain. A quoted hint stays data.
#[test]
fn consistency_hints_stay_independent() {
    use coordinode_core::graph::types::VectorConsistencyMode;
    use coordinode_core::txn::read_consistency::ReadConsistencyMode;
    let parsed = CypherFrontend::new()
        .parse("/*+ vector_consistency('exact') */ /*+ read_consistency('snapshot') */ RETURN '/*+ vector_consistency(unknown) */'")
        .expect("hints");
    assert_eq!(parsed.plan.vector_consistency, VectorConsistencyMode::Exact);
    assert_eq!(parsed.plan.read_consistency, ReadConsistencyMode::Snapshot);
}

#[test]
fn cypher_frontend_parses_valid_query() {
    let fe = CypherFrontend::new();
    let parsed = fe.parse("MATCH (n:User) RETURN n").expect("parse");
    assert!(!parsed.canonical.is_empty());
    assert_ne!(parsed.fingerprint, 0);
}

#[test]
fn same_query_has_stable_fingerprint() {
    let fe = CypherFrontend::new();
    let a = fe.parse("MATCH (n:User) RETURN n").expect("parse a");
    let b = fe.parse("MATCH (n:User) RETURN n").expect("parse b");
    assert_eq!(a.fingerprint, b.fingerprint);
    assert_eq!(a.canonical, b.canonical);
}

/// The wait a query names in a hint rides beside its plan; a query without
/// one leaves it to the session, and of two hints the later one wins.
#[test]
fn vector_build_wait_hint_is_carried_beside_the_plan() {
    let fe = CypherFrontend::new();
    let hinted = fe
        .parse("MATCH (n:Doc) RETURN n /*+ vector_build_wait('750ms') */")
        .expect("parse hinted");
    assert_eq!(
        hinted.vector_build_wait,
        Some(core::time::Duration::from_millis(750))
    );

    let plain = fe.parse("MATCH (n:Doc) RETURN n").expect("parse plain");
    assert_eq!(plain.vector_build_wait, None);

    let twice = fe
        .parse(
            "/*+ vector_build_wait('1s') */ MATCH (n:Doc) RETURN n \
             /*+ vector_build_wait('2s') */",
        )
        .expect("parse twice");
    assert_eq!(
        twice.vector_build_wait,
        Some(core::time::Duration::from_secs(2))
    );
}

#[test]
fn parse_error_surfaces_as_frontend_parse_error() {
    let fe = CypherFrontend::new();
    let err = fe.parse("this is not cypher !!!").expect_err("should fail");
    assert!(matches!(err, FrontendError::Parse(_)));
}
