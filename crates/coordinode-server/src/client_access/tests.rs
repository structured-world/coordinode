use super::*;

const KEY: &str = "k3y-of-the-ledger";

fn key_setting(key: &str, subject: &str) -> ApiKeySetting {
    ApiKeySetting {
        sha256: hex::encode(Sha256::digest(key.as_bytes())),
        subject: subject.into(),
        trust_scope: "deployment-keys".into(),
    }
}

fn with_key(key: &str) -> tonic::metadata::MetadataMap {
    let mut metadata = tonic::metadata::MetadataMap::new();
    metadata.insert(API_KEY_HEADER, key.parse().unwrap());
    metadata
}

fn certificate(subject: &str) -> Arc<AuthenticatedPrincipal> {
    Arc::new(AuthenticatedPrincipal {
        principal: PrincipalId::new(subject, "x509-issuer-spki-sha256:00").unwrap(),
        basis: AuthenticationBasis::ClientCertificate { sha256: [7; 32] },
    })
}

fn principals(keys: &[ApiKeySetting]) -> ClientAccess {
    ClientAccess::from_config(Some(ClientAccessSetting::Principals), keys, true, true).unwrap()
}

/// A configuration that chooses no client access puts nothing in force,
/// whatever else it holds: it is told apart from every other refusal and
/// never resolves to trusted access. Bug prevented: an absent setting served
/// every caller with full trust.
#[test]
fn an_unchosen_access_puts_nothing_in_force() {
    for (keys, tls, certs) in [
        (Vec::new(), false, false),
        (Vec::new(), true, true),
        (vec![key_setting(KEY, "ledger")], true, true),
    ] {
        assert_eq!(
            ClientAccess::from_config(None, &keys, tls, certs).unwrap_err(),
            ClientAccessRefusal::NotChosen
        );
    }
}

/// The start is refused for a chosen access that cannot work, naming what to
/// fix. Bug prevented: a principals deployment without TLS or without any
/// source of principals refused every request, or keys were silently ignored
/// under trusted access.
#[test]
fn a_configuration_that_cannot_prove_principals_refuses_the_start() {
    let keys = [key_setting(KEY, "ledger")];
    let refused = |setting, keys: &[ApiKeySetting], tls, certs| match ClientAccess::from_config(
        setting, keys, tls, certs,
    )
    .expect_err("refused")
    {
        ClientAccessRefusal::Invalid(reason) => reason,
        other => panic!("{other:?}"),
    };
    let p = Some(ClientAccessSetting::Principals);
    assert!(refused(p, &keys, false, true).contains("tls_cert"));
    assert!(refused(p, &[], true, false).contains("source of principals"));
    assert!(refused(Some(ClientAccessSetting::Trusted), &keys, true, true).contains("api_keys"));
    let mut twice = keys.to_vec();
    twice.push(key_setting(KEY, "other"));
    assert!(refused(p, &twice, true, true).contains("twice"));
    let mut bad = key_setting(KEY, "ledger");
    bad.sha256 = "not hex".into();
    assert!(refused(p, &[bad], true, true).contains("sha256"));

    // Either source alone is enough; tls_ca is not needed for keys.
    assert!(ClientAccess::from_config(p, &keys, true, false).is_ok());
    assert!(ClientAccess::from_config(p, &[], true, true).is_ok());
    assert!(matches!(
        ClientAccess::from_config(Some(ClientAccessSetting::Trusted), &[], false, false),
        Ok(ClientAccess::Trusted)
    ));
}

/// Under principals a request acts as the principal its credential proves:
/// the certificate's, or the key's with the key's digest as its basis. A
/// replaced key naming the same principal keeps the principal and changes
/// the basis.
#[test]
fn a_request_acts_as_the_principal_its_credential_proves() {
    let access = principals(&[key_setting(KEY, "ledger"), key_setting("rotated", "ledger")]);
    let none = tonic::metadata::MetadataMap::new();

    let by_certificate = access
        .authenticate(
            PresentedCertificate::Proved(&certificate("alice")),
            &none,
            true,
        )
        .unwrap();
    assert_eq!(
        &*by_certificate.principal().unwrap().principal.subject,
        "alice"
    );

    let by_key = access
        .authenticate(PresentedCertificate::None, &with_key(KEY), true)
        .unwrap();
    let by_rotated = access
        .authenticate(PresentedCertificate::None, &with_key("rotated"), true)
        .unwrap();
    let (first, second) = (by_key.principal().unwrap(), by_rotated.principal().unwrap());
    assert_eq!(first.principal, second.principal);
    assert_ne!(first.basis, second.basis);
    let sha256: [u8; 32] = Sha256::digest(KEY.as_bytes()).into();
    assert_eq!(first.basis, AuthenticationBasis::ApiKey { sha256 });

    let acting = by_key.acting("ledger-ns");
    assert_eq!(
        acting,
        ActingContext::Principal(Principal {
            subject: "ledger".into(),
            trust_scope: "deployment-keys".into(),
            namespace: "ledger-ns".into(),
        })
    );
}

/// Under principals nothing falls back to trusted access: no credential, an
/// unknown key, a key over plain text and two credentials at once are each
/// refused as unauthenticated. A client certificate whose principal the port
/// did not establish (the REST port) is a credential too: alone it proves no
/// principal, and beside a valid key it is refused as two credentials, never
/// taken for no certificate. Bug prevented: a request without a verified
/// principal was served with full trust, or a key won over a certificate the
/// port could not read.
#[test]
fn no_principal_is_refused_never_trusted() {
    let access = principals(&[key_setting(KEY, "ledger")]);
    let none = tonic::metadata::MetadataMap::new();
    let alice = certificate("alice");
    for (what, outcome) in [
        (
            "no credential",
            access.authenticate(PresentedCertificate::None, &none, true),
        ),
        (
            "an unknown key",
            access.authenticate(PresentedCertificate::None, &with_key("forged"), true),
        ),
        (
            "a key over plain text",
            access.authenticate(PresentedCertificate::None, &with_key(KEY), false),
        ),
        (
            "a certificate and a key",
            access.authenticate(PresentedCertificate::Proved(&alice), &with_key(KEY), true),
        ),
        (
            "an unidentified certificate",
            access.authenticate(PresentedCertificate::Unidentified, &none, true),
        ),
        (
            "an unidentified certificate and a valid key",
            access.authenticate(PresentedCertificate::Unidentified, &with_key(KEY), true),
        ),
    ] {
        let refused = outcome.expect_err(what);
        assert_eq!(refused.code(), tonic::Code::Unauthenticated, "{what}");
    }
}

/// Explicitly chosen trusted access acts with full trust whatever the
/// request carries.
#[test]
fn explicitly_trusted_access_acts_with_full_trust() {
    let access =
        ClientAccess::from_config(Some(ClientAccessSetting::Trusted), &[], false, false).unwrap();
    let acting = access
        .authenticate(
            PresentedCertificate::None,
            &tonic::metadata::MetadataMap::new(),
            false,
        )
        .unwrap()
        .acting("default");
    assert_eq!(acting, ActingContext::Trusted);
}
