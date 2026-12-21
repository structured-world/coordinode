//! Certificates for the peer tests: a CA and leaves signed by it.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::Arc;

use rcgen::{
    BasicConstraints, CertificateParams, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    KeyUsagePurpose, SanType,
};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

use super::{PeerIdentity, PeerProfile, SecurityContext, SpiffeId, TrustAnchors};

pub(crate) struct Ca {
    pub(crate) der: CertificateDer<'static>,
    issuer: Issuer<'static, KeyPair>,
}

pub(crate) fn ca() -> Ca {
    let key = KeyPair::generate().expect("key");
    let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let der = params.self_signed(&key).expect("ca").der().clone();
    Ca {
        der,
        issuer: Issuer::new(params, key),
    }
}

/// A chain and key.
pub(crate) type Credentials = (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>);

/// A leaf for `sans` (URIs if they start with `spiffe:`, DNS names
/// otherwise) and its key.
pub(crate) fn leaf(ca: &Ca, sans: &[&str]) -> Credentials {
    leaf_until(ca, sans, None)
}

/// [`leaf`], valid until `not_after` when given.
pub(crate) fn leaf_until(
    ca: &Ca,
    sans: &[&str],
    not_after: Option<std::time::SystemTime>,
) -> Credentials {
    let key = KeyPair::generate().expect("key");
    let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
    params.subject_alt_names = sans
        .iter()
        .map(|s| {
            if s.starts_with("spiffe:") {
                SanType::URI((*s).try_into().expect("uri"))
            } else {
                SanType::DnsName((*s).try_into().expect("dns"))
            }
        })
        .collect();
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ClientAuth,
        ExtendedKeyUsagePurpose::ServerAuth,
    ];
    if let Some(not_after) = not_after {
        params.not_after = not_after.into();
    }
    let cert = params.signed_by(&key, &ca.issuer).expect("leaf");
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der()));
    (vec![cert.der().clone()], key)
}

/// A CA under `parent`, and its certificate.
pub(crate) fn intermediate(parent: &Ca) -> Ca {
    let key = KeyPair::generate().expect("key");
    let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let der = params
        .signed_by(&key, &parent.issuer)
        .expect("intermediate")
        .der()
        .clone();
    Ca {
        der,
        issuer: Issuer::new(params, key),
    }
}

/// A fresh client leaf of `ca` whose subject is `dn`, RDNs in encoded order
/// (an empty list gives an empty subject).
pub(crate) fn client_leaf(ca: &Ca, dn: &[(rcgen::DnType, &str)]) -> Credentials {
    let key = KeyPair::generate().expect("key");
    let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
    params.distinguished_name = rcgen::DistinguishedName::new();
    for (kind, value) in dn {
        params.distinguished_name.push(kind.clone(), *value);
    }
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
    let cert = params.signed_by(&key, &ca.issuer).expect("leaf");
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der()));
    (vec![cert.der().clone()], key)
}

/// The SHA-256 of `bytes`, lowercase hex.
pub(crate) fn hex_sha256(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl Ca {
    /// The SubjectPublicKeyInfo of this CA's certificate, its SEQUENCE
    /// included.
    pub(crate) fn spki(&self) -> Vec<u8> {
        let cert = webpki::EndEntityCert::try_from(&self.der).expect("a CA certificate");
        cert.subject_public_key_info().as_ref().to_vec()
    }
}

pub(crate) fn provider() -> Arc<CryptoProvider> {
    crate::tls::rustcrypto_provider()
}

/// The SPIFFE profile trusting `ca` for `domain`.
pub(crate) fn spiffe(domain: &str, ca: &Ca) -> PeerProfile {
    PeerProfile::Spiffe {
        bundles: HashMap::from([(
            domain.to_owned(),
            TrustAnchors::from_der(std::slice::from_ref(&ca.der)).expect("anchor"),
        )]),
    }
}

/// A node of trust domain `td.test` named `id`.
pub(crate) fn node(ca: &Ca, id: &str) -> Arc<SecurityContext> {
    let (chain, key) = leaf(ca, &[id]);
    Arc::new(SecurityContext::new(provider(), chain, key, spiffe("td.test", ca)).expect("context"))
}

pub(crate) fn sid(s: &str) -> PeerIdentity {
    PeerIdentity::Spiffe(SpiffeId::parse(s).expect("id"))
}

/// What a test client offers in its ClientHello.
pub(crate) struct Offer {
    /// The protocol versions offered.
    pub(crate) versions: &'static [&'static rustls::SupportedProtocolVersion],
    /// The ALPN protocols offered; empty sends no ALPN extension.
    pub(crate) alpn: Vec<Vec<u8>>,
}

impl Offer {
    /// What a gRPC client offers: the provider's default versions and `h2`.
    pub(crate) fn grpc() -> Self {
        Self {
            versions: rustls::DEFAULT_VERSIONS,
            alpn: vec![b"h2".to_vec()],
        }
    }
}

/// A client configuration presenting `identity` if given, offering `offer`,
/// and accepting any server: the shared-port cases test the server's decision
/// about the client only, so no refusal comes from the client's own checks.
pub(crate) fn client_offering(
    identity: Option<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)>,
    offer: Offer,
) -> rustls::ClientConfig {
    let builder = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(offer.versions)
        .expect("versions")
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AcceptAnyServer));
    let mut config = match identity {
        Some((chain, key)) => builder.with_client_auth_cert(chain, key).expect("cert"),
        None => builder.with_no_client_auth(),
    };
    config.alpn_protocols = offer.alpn;
    config
}

/// A test client's verifier that does not check the server.
#[derive(Debug)]
struct AcceptAnyServer;

impl rustls::client::danger::ServerCertVerifier for AcceptAnyServer {
    fn verify_server_cert(
        &self,
        _: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &rustls::pki_types::ServerName<'_>,
        _: &[u8],
        _: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &provider().signature_verification_algorithms,
        )
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &provider().signature_verification_algorithms,
        )
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}
