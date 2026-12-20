//! TLS crypto provider selection and PEM loading.
//!
//! The crypto provider is chosen once at startup: the stock server picks
//! the pure-Rust [`sid_crypto::tls::rustcrypto`] one (no C FFI), and a downstream
//! distribution may select another, `aws-lc-rs` being the reason the seam
//! exists. [`install_crypto_provider`] also makes the selection rustls'
//! process default, so a dependency that builds its own TLS configuration
//! agrees with the client profile and the inter-node wire.

use std::fmt;
use std::sync::Arc;

use once_cell::sync::OnceCell;

use rustls::pki_types::pem::{Error as PemError, PemObject};

pub(crate) mod identity;

use identity::IdentityKeyProvider;

/// Re-exported for the same reason: what [`client_server_config`] returns.
pub use rustls::ServerConfig;
/// Re-exported so a caller naming a provider is guaranteed to be naming this
/// crate's rustls, not a second copy resolved elsewhere in the tree.
pub use rustls::crypto::CryptoProvider;
/// Re-exported for the same reason: what [`load_certs`] and
/// [`load_private_key`] return.
pub use rustls::pki_types::{CertificateDer, PrivateKeyDer};
/// Re-exported for the same reason: what [`client_verifier`] returns and
/// [`client_server_config`] takes.
pub use rustls::server::danger::ClientCertVerifier;

/// Errors loading PEM certificate material.
#[derive(Debug, thiserror::Error)]
pub enum TlsError {
    /// A PEM certificate or key block failed to parse.
    #[error("parse {what}: {source}")]
    Pem {
        /// What was being parsed (e.g. "certificate", "private key").
        what: &'static str,
        /// Underlying PEM decode error.
        source: PemError,
    },
    /// No private key found in the supplied PEM.
    #[error("no private key in PEM")]
    NoKey,
    /// A different provider was already installed or selected for this process.
    #[error("a different TLS crypto provider is already selected for this process")]
    ProviderConflict,
    /// The host has not explicitly selected a TLS backend.
    #[error("the host must select a TLS crypto provider before building TLS configuration")]
    ProviderNotSelected,
    /// A configured client trust anchor is invalid.
    #[error("invalid client trust anchor: {0}")]
    TrustAnchor(#[source] rustls::Error),
    /// The configured client certificate verifier cannot be built.
    #[error("invalid client certificate verifier: {0}")]
    Verifier(#[source] rustls::server::VerifierBuilderError),
    /// The private key does not satisfy the local identity policy.
    #[error("unsupported local TLS identity: {0}")]
    Identity(rustls::Error),
    /// The certificate and key make no server configuration (the provider
    /// offers no protocol the configuration asks for).
    #[error("TLS server configuration: {0}")]
    Config(#[source] rustls::Error),
    /// The chain holds no certificate.
    #[error("no certificate")]
    NoCertificate,
    /// The private key does not belong to the certificate.
    #[error("the key does not match its certificate: {0}")]
    KeyMismatch(String),
}

/// The pure-Rust crypto provider: RustCrypto algorithms, zero C FFI.
///
/// The stock server selects this explicitly during startup. Constructing it
/// does not install a process default.
#[must_use]
pub fn rustcrypto_provider() -> Arc<CryptoProvider> {
    Arc::new(sid_crypto::tls::rustcrypto::provider())
}

/// The provider selected for this process.
static SELECTED: OnceCell<InstalledProvider> = OnceCell::new();
static IDENTITY_POLICY: OnceCell<IdentityKeyProvider> = OnceCell::new();

struct InstalledProvider {
    requested: Arc<CryptoProvider>,
    effective: Arc<CryptoProvider>,
}

fn install(provider: Arc<CryptoProvider>) -> Result<InstalledProvider, TlsError> {
    if CryptoProvider::get_default().is_some() {
        return Err(TlsError::ProviderConflict);
    }
    let mut effective = provider.as_ref().clone();
    effective.key_provider =
        IDENTITY_POLICY.get_or_init(|| IdentityKeyProvider::new(provider.key_provider));
    effective
        .install_default()
        .map_err(|_| TlsError::ProviderConflict)?;
    let effective = Arc::clone(CryptoProvider::get_default().ok_or(TlsError::ProviderConflict)?);
    Ok(InstalledProvider {
        requested: provider,
        effective,
    })
}

/// Select the crypto provider for this process and install it as rustls'
/// default, so dependencies that build their own configs agree with the wire.
///
/// Call before any TLS config is built. Reusing the same selection is idempotent;
/// selecting a different provider or finding an independently installed default
/// is an error. The effective provider enforces the local identity key policy.
///
/// # Errors
/// Returns [`TlsError::ProviderConflict`] for incompatible process initialization.
pub fn install_crypto_provider(provider: Arc<CryptoProvider>) -> Result<(), TlsError> {
    let selected = SELECTED.get_or_try_init(|| install(Arc::clone(&provider)))?;
    if !Arc::ptr_eq(&selected.requested, &provider) {
        return Err(TlsError::ProviderConflict);
    }
    Ok(())
}

/// Read the host's explicit selection without choosing or installing a backend.
///
/// # Errors
/// Returns [`TlsError::ProviderNotSelected`] before host selection, or
/// [`TlsError::ProviderConflict`] if an independent component installed a default.
pub fn selected_provider() -> Result<Arc<CryptoProvider>, TlsError> {
    let Some(selected) = SELECTED.get() else {
        if CryptoProvider::get_default().is_some() {
            return Err(TlsError::ProviderConflict);
        }
        return Err(TlsError::ProviderNotSelected);
    };
    Ok(Arc::clone(&selected.effective))
}

/// Parse one or more PEM certificates into DER.
///
/// # Errors
/// [`TlsError::Pem`] if a block cannot be decoded.
pub fn load_certs(pem: &[u8]) -> Result<Vec<CertificateDer<'static>>, TlsError> {
    CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| TlsError::Pem {
            what: "certificate",
            source,
        })
}

/// Parse an allowed ECDSA or Ed25519 PEM private key into DER.
///
/// # Errors
/// [`TlsError::Pem`] on a decode error, [`TlsError::NoKey`] if none is present.
pub fn load_private_key(pem: &[u8]) -> Result<PrivateKeyDer<'static>, TlsError> {
    let key = PrivateKeyDer::from_pem_slice(pem).map_err(|source| match source {
        PemError::NoItemsFound => TlsError::NoKey,
        source => TlsError::Pem {
            what: "private key",
            source,
        },
    })?;
    identity::check_identity_key(&key).map_err(TlsError::Identity)?;
    Ok(key)
}

/// A verifier of ordinary client certificates issued by `roots`, on the
/// selected provider, for a port shared with clients. With `mandatory`
/// false a client may also connect without one.
///
/// # Errors
///
/// The host has not selected a provider, a trust anchor is invalid, or the
/// configured verifier cannot be built.
pub fn client_verifier(
    roots: Vec<CertificateDer<'static>>,
    mandatory: bool,
) -> Result<Arc<dyn rustls::server::danger::ClientCertVerifier>, TlsError> {
    let provider = selected_provider()?;
    let mut store = rustls::RootCertStore::empty();
    for root in roots {
        store.add(root).map_err(TlsError::TrustAnchor)?;
    }
    let builder =
        rustls::server::WebPkiClientVerifier::builder_with_provider(Arc::new(store), provider);
    let builder = if mandatory {
        builder
    } else {
        builder.allow_unauthenticated()
    };
    builder.build().map_err(TlsError::Verifier)
}

/// The protocols a client listener offers in ALPN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientProtocols {
    /// gRPC over HTTP/2 only, the native port (RFC 9113 §3.2 requires `h2`).
    Grpc,
    /// HTTP/2 and HTTP/1.1, a port serving HTTP clients.
    Http,
}

/// Sign a fixed message with the key and verify it with the certificate's
/// public key, on the same provider: proof that the key belongs to the
/// certificate whether or not the key can report its public half (a key that
/// cannot leaves rustls unable to tell a mismatched pair).
pub(crate) fn prove_possession(
    provider: &CryptoProvider,
    credentials: &rustls::sign::CertifiedKey,
) -> Result<(), String> {
    const MESSAGE: &[u8] = b"coordinode credential possession check";
    let algorithms = &provider.signature_verification_algorithms;
    let signer = credentials
        .key
        .choose_scheme(&algorithms.supported_schemes())
        .ok_or_else(|| "the key signs with no scheme the provider verifies".to_owned())?;
    let scheme = signer.scheme();
    let signature = signer.sign(MESSAGE).map_err(|e| format!("signing: {e}"))?;
    let leaf = credentials.end_entity_cert().map_err(|e| e.to_string())?;
    let cert = webpki::EndEntityCert::try_from(leaf).map_err(|e| e.to_string())?;
    let verified = algorithms
        .mapping
        .iter()
        .filter(|(s, _)| *s == scheme)
        .flat_map(|(_, algs)| algs.iter())
        .any(|alg| cert.verify_signature(*alg, MESSAGE, &signature).is_ok());
    if verified {
        Ok(())
    } else {
        Err("the certificate does not verify the key's signature".to_owned())
    }
}

/// The client profile's server identity: a certificate chain and a key of a
/// supported local identity algorithm, proven to belong together. Built once
/// at startup and shared by every client listener.
#[derive(Clone)]
pub struct ClientCredentials(Arc<rustls::sign::CertifiedKey>);

impl fmt::Debug for ClientCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientCredentials").finish_non_exhaustive()
    }
}

impl ClientCredentials {
    /// Admit `chain` and `key` on the selected provider.
    ///
    /// # Errors
    ///
    /// The chain is empty, the key does not satisfy the local identity
    /// policy, the host has not selected a provider, or the key does not
    /// belong to the certificate.
    pub fn new(
        chain: Vec<CertificateDer<'static>>,
        key: PrivateKeyDer<'static>,
    ) -> Result<Self, TlsError> {
        if chain.is_empty() {
            return Err(TlsError::NoCertificate);
        }
        // The selected provider's key loading already enforces the local
        // identity policy (see `install`).
        let provider = selected_provider()?;
        let signing = provider
            .key_provider
            .load_private_key(key)
            .map_err(TlsError::Identity)?;
        let credentials = rustls::sign::CertifiedKey::new(chain, signing);
        prove_possession(&provider, &credentials).map_err(TlsError::KeyMismatch)?;
        Ok(Self(Arc::new(credentials)))
    }
}

/// The server configuration of the client profile presenting `credentials`,
/// on the selected provider: `clients` verifies client certificates when
/// given, none are asked for without it. Only TLS 1.3 is offered, the version
/// client connections require; inter-node connections keep their own profile
/// and are not configured here.
///
/// # Errors
///
/// The host has not selected a provider, or it offers no TLS 1.3.
pub fn client_server_config(
    credentials: &ClientCredentials,
    clients: Option<Arc<dyn rustls::server::danger::ClientCertVerifier>>,
    protocols: ClientProtocols,
) -> Result<rustls::ServerConfig, TlsError> {
    let builder = rustls::ServerConfig::builder_with_provider(selected_provider()?)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(TlsError::Config)?;
    let builder = match clients {
        Some(clients) => builder.with_client_cert_verifier(clients),
        None => builder.with_no_client_auth(),
    };
    let mut config = builder.with_cert_resolver(Arc::new(rustls::sign::SingleCertAndKey::from(
        Arc::clone(&credentials.0),
    )));
    config.alpn_protocols = match protocols {
        ClientProtocols::Grpc => vec![b"h2".to_vec()],
        ClientProtocols::Http => vec![b"h2".to_vec(), b"http/1.1".to_vec()],
    };
    Ok(config)
}

#[cfg(test)]
mod tls_tests;
