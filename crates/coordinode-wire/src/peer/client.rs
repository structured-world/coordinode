//! Who a client's verified certificate says the client is.
//!
//! A client is the principal whose subject is its certificate's full subject
//! distinguished name, in the exact encoding the certificate carries, and
//! whose trust scope is the key of the CA that signed it: the same subject
//! under another signing key is another principal, and a certificate reissued
//! with the same encoded subject under the same signing key is the same
//! principal under a new authentication basis, the certificate itself. Two
//! spellings of one name that encode differently are two subjects.
//!
//! The principal is read once per connection, when its TLS handshake ends,
//! from the path the chain verifies along: the TLS verifier reports only that
//! the chain verified, and the presented chain need not hold its root.

use coordinode_core::access::{
    AuthenticatedPrincipal, AuthenticationBasis, BadPrincipal, MAX_PRINCIPAL_PART_BYTES,
    PrincipalId,
};
use rustls::pki_types::{CertificateDer, SignatureVerificationAlgorithm, UnixTime};
use sha2::{Digest as _, Sha256};

use super::der::{self, DerError, NameError};
use super::verify::{PeerError, TrustAnchors};

/// What every client issuer scope starts with: the SHA-256 of the issuing
/// CA's SubjectPublicKeyInfo, in lowercase hex, follows.
pub const CLIENT_ISSUER_PREFIX: &str = "x509-issuer-spki-sha256:";

/// The anchors a client certificate's chain must end at, and the signature
/// algorithms it is verified with. Built only with the client profile's TLS
/// verifier, from the same roots and provider, so a handshake's verdict and
/// this trust always agree.
#[derive(Clone)]
pub(crate) struct ClientTrust {
    anchors: TrustAnchors,
    algorithms: &'static [&'static dyn SignatureVerificationAlgorithm],
    /// The issuer scope of the one anchor, when there is exactly one: a
    /// leaf sent alone that the handshake verified can only have been
    /// signed by it.
    sole_anchor_scope: Option<Box<str>>,
}

/// How the chain a connection presents was checked by its TLS handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClientHandshake {
    /// A full handshake: the client certificate verifier accepted the chain
    /// under this trust just now.
    VerifiedNow,
    /// A resumed session: the chain comes from an earlier handshake and is
    /// not verified again by TLS.
    Resumed,
}

impl core::fmt::Debug for ClientTrust {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ClientTrust")
            .field("anchors", &self.anchors)
            .finish_non_exhaustive()
    }
}

impl ClientTrust {
    /// Trust in the DER CA certificates `roots`, verified with `provider`'s
    /// signature algorithms.
    ///
    /// # Errors
    ///
    /// A certificate is not usable as a trust anchor.
    pub(crate) fn new(
        roots: &[CertificateDer<'_>],
        provider: &rustls::crypto::CryptoProvider,
    ) -> Result<Self, PeerError> {
        let anchors = TrustAnchors::from_der(roots)?;
        // The SPKI as the verified path reports an anchor's.
        let sole_anchor_scope = match anchors.as_slice() {
            [anchor] => Some(issuer_scope(webpki::spki_for_anchor(anchor).as_ref()).into()),
            _ => None,
        };
        Ok(Self {
            anchors,
            algorithms: provider.signature_verification_algorithms.all,
            sole_anchor_scope,
        })
    }

    /// The identity the client chain `chain` (leaf first) establishes at
    /// `now` under this trust, as `handshake` checked it.
    ///
    /// A leaf sent alone that the handshake verified under a sole anchor is
    /// not verified again: that anchor signed it. Every other chain,
    /// including any chain of a resumed session, is verified here for client
    /// authentication, and the signing CA is read from the verified path.
    ///
    /// # Errors
    ///
    /// [`ClientIdentityError::Chain`]: the chain does not verify. The
    /// others: the leaf names no usable subject.
    pub(crate) fn identify(
        &self,
        chain: &[CertificateDer<'_>],
        now: UnixTime,
        handshake: ClientHandshake,
    ) -> Result<AuthenticatedPrincipal, ClientIdentityError> {
        let (leaf, intermediates) = chain
            .split_first()
            .ok_or_else(|| ClientIdentityError::Chain("no certificate".into()))?;
        let cert = webpki::EndEntityCert::try_from(leaf)
            .map_err(|e| ClientIdentityError::Chain(e.to_string()))?;
        let read_from_path: String;
        let issuer: &str = match (&self.sole_anchor_scope, intermediates, handshake) {
            (Some(scope), [], ClientHandshake::VerifiedNow) => scope,
            _ => {
                let path = cert
                    .verify_for_usage(
                        self.algorithms,
                        self.anchors.as_slice(),
                        intermediates,
                        now,
                        webpki::KeyUsage::client_auth(),
                        None,
                        None,
                    )
                    .map_err(|e| ClientIdentityError::Chain(e.to_string()))?;
                // The CA that signed the leaf: the nearest intermediate of
                // the verified path, or its anchor when it signed the leaf.
                read_from_path = issuer_scope(path.issuer_spki().as_ref());
                &read_from_path
            }
        };
        // A subject past the principal's limit names no principal: it is
        // never cut down to one that would name someone else.
        let subject = match der::name_rfc4514(cert.subject(), MAX_PRINCIPAL_PART_BYTES) {
            Ok(subject) => subject,
            Err(NameError::Malformed(e)) => return Err(ClientIdentityError::Subject(e)),
            Err(NameError::Longer { limit }) => {
                return Err(ClientIdentityError::SubjectTooLong { limit });
            }
        };
        if subject.is_empty() {
            return Err(ClientIdentityError::EmptySubject);
        }
        let principal =
            PrincipalId::new(&subject, issuer).map_err(ClientIdentityError::Principal)?;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&Sha256::digest(leaf.as_ref()));
        Ok(AuthenticatedPrincipal {
            principal,
            basis: AuthenticationBasis::ClientCertificate { sha256 },
        })
    }
}

/// Why a client chain establishes no identity.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ClientIdentityError {
    /// The chain does not verify under the client trust.
    #[error("the client certificate chain does not verify: {0}")]
    Chain(String),
    /// The leaf's subject is not strict DER.
    #[error("the client certificate's subject: {0}")]
    Subject(DerError),
    /// The leaf's subject holds no attribute.
    #[error("the client certificate names no subject")]
    EmptySubject,
    /// The leaf's subject, written out, is longer than a principal may be.
    #[error("the client certificate's subject exceeds {limit} bytes")]
    SubjectTooLong {
        /// The principal's limit, in bytes.
        limit: usize,
    },
    /// The subject and issuer make no principal.
    #[error("the client certificate names no principal: {0}")]
    Principal(BadPrincipal),
}

/// The issuer scope of the CA whose SubjectPublicKeyInfo, SEQUENCE
/// included, is `spki`.
fn issuer_scope(spki: &[u8]) -> String {
    format!("{CLIENT_ISSUER_PREFIX}{}", hex(&Sha256::digest(spki)))
}

/// `bytes` in lowercase hex.
fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing to a String does not fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
