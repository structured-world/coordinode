use std::collections::HashMap;

use super::*;

/// Two attempts of one statement carry one intent whatever order their
/// parameters were built in; a different statement or value another.
#[test]
fn a_statement_intent_depends_on_text_and_values_only() {
    let params = |pairs: &[(&str, i64)]| -> HashMap<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::Int(*v)))
            .collect()
    };
    let query = "CREATE (:T {a: $a, b: $b})";
    let one = statement_intent(query, Some(&params(&[("a", 1), ("b", 2)])));
    let reordered = statement_intent(query, Some(&params(&[("b", 2), ("a", 1)])));
    assert_eq!(one, reordered);
    assert_ne!(
        one,
        statement_intent(query, Some(&params(&[("a", 1), ("b", 3)])))
    );
    assert_ne!(one, statement_intent("CREATE (:U)", None));
    assert_eq!(
        statement_intent("CREATE (:U)", None),
        statement_intent("CREATE (:U)", Some(&HashMap::new()))
    );
}

/// A statement's intent is the digest of its tag, its text and its parameters
/// by name, each length before what it measures, as issuers' records already
/// hold it. Bug prevented: a retry across an upgrade told apart from its own
/// first attempt because the digest was taken of other bytes.
#[test]
fn a_statement_intent_digests_the_measured_encoding_of_its_values() {
    let query = "CREATE (:T {a: $a, b: $b})";
    // Longer than one block of the digest.
    let long = Value::Array(vec![Value::String("x".repeat(300)), Value::Null]);
    let params = HashMap::from([("b".to_owned(), long), ("a".to_owned(), Value::Int(1))]);
    let mut hasher = Sha256::new();
    hasher.update(STATEMENT_INTENT_TAG);
    hasher.update(b"cypher");
    hasher.update((query.len() as u64).to_be_bytes());
    hasher.update(query.as_bytes());
    hasher.update(2u64.to_be_bytes());
    for name in ["a", "b"] {
        let encoded = rmp_serde::to_vec(&params[name]).unwrap();
        hasher.update((name.len() as u64).to_be_bytes());
        hasher.update(name.as_bytes());
        hasher.update((encoded.len() as u64).to_be_bytes());
        hasher.update(&encoded);
    }
    let expected = IntentDigest(hasher.finalize().into());
    assert_eq!(statement_intent(query, Some(&params)), expected);
}

/// A package's intent is the digest of its tag, the length of its encoding and
/// the encoding, as issuers' records already hold it.
/// Bug prevented: a retry across an upgrade told apart from its own first
/// attempt because the digest was taken of other bytes.
#[test]
fn a_package_intent_digests_the_tagged_and_measured_encoding() {
    let digest_of = |package: &crate::SchemaPackage| {
        let encoded = rmp_serde::to_vec(package).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(b"coordinode/operation/schema-package/v1");
        hasher.update((encoded.len() as u64).to_be_bytes());
        hasher.update(&encoded);
        IntentDigest(hasher.finalize().into())
    };
    let named = |name: &str| crate::SchemaPackage {
        constraints: vec![crate::PackageConstraint {
            name: None,
            label: name.into(),
            // Longer than one block of the digest.
            properties: vec!["p".repeat(300), "q".into()],
            kind: coordinode_core::schema::definition::ConstraintKind::Unique,
            scope: None,
            on_duplicate_rename: None,
        }],
        ..crate::SchemaPackage::default()
    };
    let user = named("User");
    assert_eq!(package_intent(&user).unwrap(), digest_of(&user));
    let nothing = crate::SchemaPackage::default();
    assert_eq!(package_intent(&nothing).unwrap(), digest_of(&nothing));
    assert_ne!(
        package_intent(&user).unwrap(),
        package_intent(&named("Role")).unwrap()
    );
}

/// A transaction's intent is its statements in order.
#[test]
fn a_chain_intent_is_ordered() {
    let a = statement_intent("CREATE (:A)", None);
    let b = statement_intent("CREATE (:B)", None);
    let ab = chain_intent(&chain_intent(&EMPTY_CHAIN, &a), &b);
    let ba = chain_intent(&chain_intent(&EMPTY_CHAIN, &b), &a);
    assert_ne!(ab, ba);
    assert_eq!(ab, chain_intent(&chain_intent(&EMPTY_CHAIN, &a), &b));
}

/// An issuer hands out increasing numbers and stops at the end of the
/// space instead of wrapping onto numbers it handed out.
#[test]
fn an_issuer_numbers_writes_and_never_wraps() {
    let domain = DeploymentId([2; 16]);
    let issuer = OperationIssuer::new(IssuerId([1; 16]), 3, 1, domain);
    let first = issuer.next().unwrap();
    let second = issuer.next().unwrap();
    assert_eq!((first.op.sequence, second.op.sequence), (1, 2));
    assert_eq!(first.op.incarnation, 3);
    assert_eq!(issuer.next_sequence(), 3);

    assert_eq!(first.deployment, domain);

    let last = OperationIssuer::new(IssuerId([1; 16]), 3, u64::MAX, domain);
    assert_eq!(last.next(), Err(IssuerExhausted));
}
