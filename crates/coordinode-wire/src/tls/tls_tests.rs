#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use super::identity::IdentityKeyProvider;
use super::{
    ClientCredentials, ClientProtocols, CryptoProvider, TlsError, client_server_config,
    client_verifier, install_crypto_provider, load_certs, load_private_key, rustcrypto_provider,
    selected_provider,
};
use rcgen::{BasicConstraints, CertificateParams, ExtendedKeyUsagePurpose, IsCa, KeyPair};

/// Generate a self-signed CA: an [`rcgen::Issuer`] that owns the CA params
/// + key for signing leaf certs.
fn gen_ca() -> rcgen::Issuer<'static, KeyPair> {
    let key = KeyPair::generate().expect("ca key");
    let mut params = CertificateParams::new(Vec::new()).expect("ca params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    rcgen::Issuer::new(params, key)
}

/// Issue a leaf cert signed by `issuer` for `san`. Returns (cert PEM, key PEM).
fn issue(issuer: &rcgen::Issuer<'_, KeyPair>, san: &str) -> (String, String) {
    let key = KeyPair::generate().expect("leaf key");
    let mut params = CertificateParams::new(vec![san.to_string()]).expect("leaf params");
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let cert = params.signed_by(&key, issuer).expect("leaf sign");
    (cert.pem(), key.serialize_pem())
}

#[test]
fn load_certs_and_key_round_trip() {
    let ca = gen_ca();
    let (cert_pem, key_pem) = issue(&ca, "localhost");
    assert_eq!(load_certs(cert_pem.as_bytes()).expect("certs").len(), 1);
    load_private_key(key_pem.as_bytes()).expect("key");
}

// Admission must preserve every supported identity algorithm before backend key loading.
#[test]
fn local_identity_admission_accepts_supported_algorithms() {
    let provider = rustcrypto_provider();
    let policy = IdentityKeyProvider::new(provider.key_provider);
    for algorithm in [
        &rcgen::PKCS_ECDSA_P256_SHA256,
        &rcgen::PKCS_ECDSA_P384_SHA384,
        &rcgen::PKCS_ED25519,
    ] {
        let key = KeyPair::generate_for(algorithm).expect("identity key");
        let key = load_private_key(key.serialize_pem().as_bytes()).expect("admitted identity");
        rustls::crypto::KeyProvider::load_private_key(&policy, key).expect("backend signing key");
    }
}

#[test]
fn load_private_key_missing_is_error() {
    // A PEM with only a certificate, no key.
    let ca = gen_ca();
    let (cert_pem, _key) = issue(&ca, "localhost");
    assert!(matches!(
        load_private_key(cert_pem.as_bytes()),
        Err(TlsError::NoKey)
    ));
}

// The client profile's key must be its certificate's: two valid P-256 keys,
// the certificate issued for one and the other configured, are refused at
// load (the provider's keys cannot report their public half, so rustls alone
// would accept the pair and every client handshake would then fail). The
// matching pair is admitted.
#[test]
fn client_credentials_refuse_a_key_that_is_not_the_certificates() {
    install_crypto_provider(rustcrypto_provider()).expect("explicit selection");
    let ca = gen_ca();
    let (cert_pem, key_pem) = issue(&ca, "localhost");
    let (_, other_key_pem) = issue(&ca, "localhost");
    let chain = load_certs(cert_pem.as_bytes()).expect("certs");
    let other = load_private_key(other_key_pem.as_bytes()).expect("key");
    assert!(matches!(
        ClientCredentials::new(chain.clone(), other),
        Err(TlsError::KeyMismatch(_))
    ));
    let own = load_private_key(key_pem.as_bytes()).expect("key");
    let credentials = ClientCredentials::new(chain, own).expect("the matching pair");
    let config = client_server_config(&credentials, None, ClientProtocols::Grpc).expect("config");
    assert_eq!(config.alpn_protocols, vec![b"h2".to_vec()]);
}

// A lookup must leave backend ownership with the host, including its global rustls slot.
#[test]
fn reading_an_unselected_provider_does_not_install_one() {
    assert!(CryptoProvider::get_default().is_none());
    assert!(matches!(
        selected_provider(),
        Err(TlsError::ProviderNotSelected)
    ));
    assert!(CryptoProvider::get_default().is_none());
    install_crypto_provider(rustcrypto_provider()).expect("explicit selection");
    selected_provider().expect("selected provider");
}

// Building client trust cannot silently make the process-wide backend decision.
#[test]
fn an_unselected_client_verifier_does_not_install_a_provider() {
    let ca = gen_ca();
    let (cert_pem, _) = issue(&ca, "localhost");
    let roots = load_certs(cert_pem.as_bytes()).expect("trust anchor");
    assert!(CryptoProvider::get_default().is_none());
    assert!(matches!(
        client_verifier(roots.clone(), true),
        Err(TlsError::ProviderNotSelected)
    ));
    assert!(CryptoProvider::get_default().is_none());
    install_crypto_provider(rustcrypto_provider()).expect("explicit selection");
    client_verifier(roots, true).expect("configured verifier");
}

// An already installed process provider must not be hidden by a separate wire selection.
#[test]
fn conflicting_process_provider_is_an_error() {
    rustcrypto_provider()
        .as_ref()
        .clone()
        .install_default()
        .unwrap();
    assert!(matches!(
        install_crypto_provider(rustcrypto_provider()),
        Err(TlsError::ProviderConflict)
    ));
    assert!(matches!(
        selected_provider(),
        Err(TlsError::ProviderConflict)
    ));
}

// Reusing one explicit selection is idempotent and every transport sees rustls' actual default.
#[test]
fn selected_and_process_providers_are_identical() {
    let provider = rustcrypto_provider();
    install_crypto_provider(Arc::clone(&provider)).unwrap();
    install_crypto_provider(provider).unwrap();
    let selected = selected_provider().unwrap();
    assert!(Arc::ptr_eq(
        &selected,
        CryptoProvider::get_default().unwrap()
    ));
    assert!(matches!(
        install_crypto_provider(rustcrypto_provider()),
        Err(TlsError::ProviderConflict)
    ));
}
