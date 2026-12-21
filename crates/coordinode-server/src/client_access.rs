//! Who a client request acts as.
//!
//! The deployment chooses it explicitly before any request: under
//! `principals` every request acts as the principal its credentials prove, a
//! client certificate verified when its connection was accepted or an API key
//! it carries, and a request that proves none does no tenant work; under
//! `trusted` every caller acts with full trust. A configuration that chooses
//! neither puts nothing in force, and missing or failed credentials never
//! select trusted access.

use std::sync::Arc;

use coordinode_core::access::{AuthenticatedPrincipal, AuthenticationBasis, PrincipalId};
use coordinode_core::txn::command::{ActingContext, Principal};
use sha2::{Digest as _, Sha256};

use crate::config::{ApiKeySetting, ClientAccessSetting};

/// The metadata key a request carries its API key under.
pub(crate) const API_KEY_HEADER: &str = "x-coordinode-api-key";

/// How the client requests of this server are authenticated.
#[derive(Debug)]
pub(crate) enum ClientAccess {
    /// Every request acts as the principal its credentials prove.
    Principals(ApiKeys),
    /// Every request acts with full trust, as the configuration chose.
    Trusted,
}

impl ClientAccess {
    /// For whom this member runs the commands its peers route: the same
    /// choice as for its own clients.
    pub(crate) fn routed_actors(&self) -> coordinode_embed::replication::routing::RoutedActors {
        use coordinode_embed::replication::routing::RoutedActors;
        match self {
            Self::Principals(_) => RoutedActors::PrincipalsOnly,
            Self::Trusted => RoutedActors::TrustedAndPrincipals,
        }
    }
}

/// Why the client access of a configuration cannot be put in force.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ClientAccessRefusal {
    /// The configuration chose no client access. Nothing is chosen in its
    /// place: neither trusted access nor any other.
    #[error(
        "client_access is not set: choose `principals` (every session acts as a verified \
         principal) or `trusted` (every caller shares one trust domain)"
    )]
    NotChosen,
    /// The chosen access cannot work with the rest of the configuration.
    #[error("{0}")]
    Invalid(String),
}

/// The API keys of the deployment, by the SHA-256 of each key.
#[derive(Debug, Default)]
pub(crate) struct ApiKeys(rustc_hash::FxHashMap<[u8; 32], PrincipalId>);

/// The client certificate a request's connection presented, as far as the
/// port it arrived on established it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PresentedCertificate<'a> {
    /// The connection presented none.
    None,
    /// It presented one and the port established its principal when the
    /// connection was accepted.
    Proved(&'a Arc<AuthenticatedPrincipal>),
    /// It presented one the handshake verified, and the port established no
    /// principal for it: a credential all the same, never taken for its
    /// absence when the request also carries an API key.
    Unidentified,
}

/// What a client request acts as, established once for it.
#[derive(Debug, Clone)]
pub(crate) enum Authenticated {
    /// Full trust, as the configuration chose.
    Trusted,
    /// The principal its credentials proved, and the credential.
    Principal(Arc<AuthenticatedPrincipal>),
}

impl Authenticated {
    /// The acting context of a request bound to `namespace`.
    pub(crate) fn acting(&self, namespace: &str) -> ActingContext {
        match self {
            Self::Trusted => ActingContext::Trusted,
            Self::Principal(authenticated) => ActingContext::Principal(Principal {
                subject: Arc::clone(&authenticated.principal.subject),
                trust_scope: Arc::clone(&authenticated.principal.trust_scope),
                namespace: namespace.into(),
            }),
        }
    }

    /// The acting context of a command of the deployment rather than of one
    /// namespace (operation control): explicitly chosen full trust, or the
    /// verified principal, bound to the namespace the request names when it
    /// names one and to none (an empty name) otherwise.
    pub(crate) fn acting_on_deployment(&self, namespace: Option<&str>) -> ActingContext {
        self.acting(namespace.unwrap_or_default())
    }

    /// The principal and its credential, when there is one.
    pub(crate) fn principal(&self) -> Option<&Arc<AuthenticatedPrincipal>> {
        match self {
            Self::Trusted => None,
            Self::Principal(authenticated) => Some(authenticated),
        }
    }
}

impl ClientAccess {
    /// The access `setting` chooses, with the API keys `keys`, checked
    /// against the rest of the client profile: `principals` needs the
    /// client TLS of `tls_cert` (an API key travels only over TLS, and a
    /// client certificate exists only there) and at least one source of
    /// principals, client certificates verified against `tls_ca` or an API
    /// key; API keys exist only under `principals`.
    ///
    /// # Errors
    ///
    /// [`ClientAccessRefusal::NotChosen`] when `setting` is absent;
    /// [`ClientAccessRefusal::Invalid`] naming what to fix otherwise.
    pub(crate) fn from_config(
        setting: Option<ClientAccessSetting>,
        keys: &[ApiKeySetting],
        tls: bool,
        verifies_client_certificates: bool,
    ) -> Result<Self, ClientAccessRefusal> {
        let invalid = |reason: &str| ClientAccessRefusal::Invalid(reason.to_owned());
        match setting {
            None => Err(ClientAccessRefusal::NotChosen),
            Some(ClientAccessSetting::Principals) => {
                if !tls {
                    return Err(invalid(
                        "client_access: principals needs the client TLS of tls_cert and \
                         tls_key: credentials are proved only over TLS",
                    ));
                }
                if keys.is_empty() && !verifies_client_certificates {
                    return Err(invalid(
                        "client_access: principals needs a source of principals: client \
                         certificates verified against tls_ca, or api_keys",
                    ));
                }
                Ok(Self::Principals(
                    ApiKeys::from_config(keys).map_err(ClientAccessRefusal::Invalid)?,
                ))
            }
            Some(ClientAccessSetting::Trusted) if !keys.is_empty() => {
                Err(invalid("api_keys need client_access: principals"))
            }
            Some(ClientAccessSetting::Trusted) => Ok(Self::Trusted),
        }
    }

    /// What `request` acts as: the client certificate its connection proved
    /// when it was accepted, or the API key its metadata carries over TLS.
    ///
    /// # Errors
    ///
    /// As [`Self::authenticate`].
    pub(crate) fn authenticate_request<T>(
        &self,
        request: &tonic::Request<T>,
    ) -> Result<Authenticated, tonic::Status> {
        // The profile layer moved the TLS information of a client
        // connection where `peer_certs` reads it.
        let tls = request.extensions().get::<tonic::transport::server::TlsConnectInfo<
            tonic::transport::server::TcpConnectInfo,
        >>();
        let proved = request
            .extensions()
            .get::<coordinode_wire::peer::PeerConnectInfo>()
            .and_then(|info| info.client.as_ref());
        let certificate = match proved {
            Some(principal) => PresentedCertificate::Proved(principal),
            None if tls
                .and_then(tonic::transport::server::TlsConnectInfo::peer_certs)
                .is_some_and(|chain| !chain.is_empty()) =>
            {
                PresentedCertificate::Unidentified
            }
            None => PresentedCertificate::None,
        };
        self.authenticate(certificate, request.metadata(), tls.is_some())
    }

    /// What a request acts as: under `principals`, the principal of the
    /// client certificate its connection proved (`certificate`) or of the
    /// API key `metadata` carries, over a TLS connection (`over_tls`).
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` under `principals` for a request that proves no
    /// principal, carries an API key the deployment did not issue or one over
    /// plain text, or presents both a certificate and a key.
    pub(crate) fn authenticate(
        &self,
        certificate: PresentedCertificate<'_>,
        metadata: &tonic::metadata::MetadataMap,
        over_tls: bool,
    ) -> Result<Authenticated, tonic::Status> {
        let keys = match self {
            Self::Trusted => return Ok(Authenticated::Trusted),
            Self::Principals(keys) => keys,
        };
        let key = metadata.get(API_KEY_HEADER);
        match (certificate, key) {
            (PresentedCertificate::Proved(_) | PresentedCertificate::Unidentified, Some(_)) => {
                Err(tonic::Status::unauthenticated(
                    "a request proves one principal: a client certificate or an API key, not both",
                ))
            }
            (PresentedCertificate::Proved(certificate), None) => {
                Ok(Authenticated::Principal(Arc::clone(certificate)))
            }
            (PresentedCertificate::Unidentified, None) => Err(tonic::Status::unauthenticated(
                "the client certificate this connection presented establishes no principal here",
            )),
            (PresentedCertificate::None, Some(_)) if !over_tls => Err(
                tonic::Status::unauthenticated("an API key is accepted only over TLS"),
            ),
            (PresentedCertificate::None, Some(key)) => {
                let sha256: [u8; 32] = Sha256::digest(key.as_bytes()).into();
                let principal = keys.0.get(&sha256).ok_or_else(|| {
                    tonic::Status::unauthenticated("the API key is not one this deployment issued")
                })?;
                Ok(Authenticated::Principal(Arc::new(AuthenticatedPrincipal {
                    principal: principal.clone(),
                    basis: AuthenticationBasis::ApiKey { sha256 },
                })))
            }
            (PresentedCertificate::None, None) => Err(tonic::Status::unauthenticated(
                "this deployment serves tenant data to authenticated principals only: \
                 present a client certificate or an API key",
            )),
        }
    }
}

impl ApiKeys {
    /// The keys of `settings`.
    fn from_config(settings: &[ApiKeySetting]) -> Result<Self, String> {
        let mut keys = rustc_hash::FxHashMap::default();
        for (index, setting) in settings.iter().enumerate() {
            let mut sha256 = [0u8; 32];
            hex::decode_to_slice(&setting.sha256, &mut sha256).map_err(|e| {
                format!("api_keys[{index}].sha256: 64 hex digits of the key's SHA-256: {e}")
            })?;
            let principal = PrincipalId::new(&setting.subject, &setting.trust_scope)
                .map_err(|e| format!("api_keys[{index}]: {e}"))?;
            if keys.insert(sha256, principal).is_some() {
                return Err(format!("api_keys[{index}]: the same key is listed twice"));
            }
        }
        Ok(Self(keys))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
