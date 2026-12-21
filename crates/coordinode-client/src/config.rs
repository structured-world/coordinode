//! Client configuration and builder.

/// Configuration for a [`super::CoordinodeClient`] connection.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// gRPC endpoint to connect to (e.g. `"http://localhost:7080"`).
    pub(crate) endpoint: String,

    /// When `true`, every query automatically attaches the caller's source
    /// location (`file:line`) as gRPC metadata. The server records this in the
    /// query advisor, which can then map suggestions to exact application code.
    ///
    /// Default: `false`. Enable in development/staging; keep disabled in
    /// production to avoid any overhead.
    pub(crate) debug_source_tracking: bool,

    /// Optional application name sent alongside the source location.
    /// Appears in query advisor output as "App: my-service".
    pub(crate) app_name: String,

    /// Optional application version sent alongside the source location.
    pub(crate) app_version: String,

    /// How statements reach the server.
    pub(crate) transport: Transport,

    /// Whether a causal read whose bound the serving member does not meet is
    /// refused at once; otherwise it waits for as long as the call may run.
    pub(crate) immediate_reads: bool,

    /// How long each statement may run on the server, in milliseconds from
    /// its receipt, 0 for no limit; `None` takes the server's.
    pub(crate) statement_timeout_ms: Option<u64>,

    /// The namespace every call and the session work in, as the metadata
    /// value naming it; a server refuses tenant data to a client that names
    /// none.
    pub(crate) namespace: Option<tonic::metadata::AsciiMetadataValue>,

    /// Further endpoints of the same group this client may reach, beside
    /// `endpoint`; a read that may be served away from the leader goes to
    /// the one that answers this client fastest.
    pub(crate) endpoints: Vec<String>,

    /// How every connection of this client is protected: the same for each
    /// endpoint, so no endpoint is ever reached without the TLS the client
    /// was built with.
    pub(crate) security: crate::transport::Security,

    /// The API key every call and the session carry, when the client
    /// authenticates with one.
    pub(crate) api_key: Option<tonic::metadata::AsciiMetadataValue>,
}

/// The metadata key a call carries its API key under.
pub(crate) const API_KEY_HEADER: &str = "x-coordinode-api-key";

/// The TLS a client uses for `https` endpoints: the CA certificates that
/// issue the servers' certificates and, for a server that verifies clients,
/// the certificate and key this client proves itself with.
///
/// TLS 1.3 only, over the pure-Rust RustCrypto provider; the local key must
/// be ECDSA or Ed25519.
///
/// # Examples
///
/// ```no_run
/// # tokio_test::block_on(async {
/// use coordinode_client::{ClientTls, CoordinodeClient};
///
/// let tls = ClientTls::from_ca_pem(&std::fs::read("ca.pem").unwrap())
///     .unwrap()
///     .with_identity_pem(
///         &std::fs::read("client.crt").unwrap(),
///         &std::fs::read("client.key").unwrap(),
///     )
///     .unwrap();
/// let mut client = CoordinodeClient::builder("https://db.example:7080")
///     .namespace("default")
///     .tls(tls)
///     .build()
///     .await
///     .unwrap();
/// # })
/// ```
pub struct ClientTls {
    roots: Vec<rustls::pki_types::CertificateDer<'static>>,
    identity: Option<(
        Vec<rustls::pki_types::CertificateDer<'static>>,
        rustls::pki_types::PrivateKeyDer<'static>,
    )>,
}

impl std::fmt::Debug for ClientTls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientTls")
            .field("roots", &self.roots.len())
            .field("identity", &self.identity.is_some())
            .finish()
    }
}

impl ClientTls {
    /// Trust the servers whose certificates chain to the CA certificates in
    /// `pem`.
    ///
    /// # Errors
    ///
    /// [`super::ClientError::Tls`] for PEM holding no certificate or one that
    /// does not parse.
    pub fn from_ca_pem(pem: &[u8]) -> Result<Self, super::ClientError> {
        use rustls::pki_types::pem::PemObject as _;
        let roots = rustls::pki_types::CertificateDer::pem_slice_iter(pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| super::ClientError::Tls(format!("CA certificates: {e}")))?;
        if roots.is_empty() {
            return Err(super::ClientError::Tls(
                "the CA PEM holds no certificate".into(),
            ));
        }
        Ok(Self {
            roots,
            identity: None,
        })
    }

    /// Prove this client with the certificate chain in `cert_pem` (leaf
    /// first) and the private key in `key_pem`, to a server that verifies
    /// client certificates. The server names the client by the certificate's
    /// subject and the CA that issued it.
    ///
    /// # Errors
    ///
    /// [`super::ClientError::Tls`] for PEM that does not parse, a chain with
    /// no certificate, or a missing key.
    pub fn with_identity_pem(
        mut self,
        cert_pem: &[u8],
        key_pem: &[u8],
    ) -> Result<Self, super::ClientError> {
        use rustls::pki_types::pem::PemObject as _;
        let chain = rustls::pki_types::CertificateDer::pem_slice_iter(cert_pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| super::ClientError::Tls(format!("client certificate: {e}")))?;
        if chain.is_empty() {
            return Err(super::ClientError::Tls(
                "the client certificate PEM holds no certificate".into(),
            ));
        }
        let key = rustls::pki_types::PrivateKeyDer::from_pem_slice(key_pem)
            .map_err(|e| super::ClientError::Tls(format!("client key: {e}")))?;
        self.identity = Some((chain, key));
        Ok(self)
    }

    /// The rustls configuration of every connection: TLS 1.3, ALPN `h2`, the
    /// servers verified against the roots, and this client's identity when
    /// it has one.
    fn client_config(self) -> Result<rustls::ClientConfig, super::ClientError> {
        let provider = std::sync::Arc::new(sid_crypto::tls::rustcrypto::provider());
        let mut roots = rustls::RootCertStore::empty();
        for root in self.roots {
            roots
                .add(root)
                .map_err(|e| super::ClientError::Tls(format!("CA certificate: {e}")))?;
        }
        let builder = rustls::ClientConfig::builder_with_provider(std::sync::Arc::clone(&provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|e| super::ClientError::Tls(e.to_string()))?
            .with_root_certificates(roots);
        let mut config = match self.identity {
            Some((chain, key)) => {
                // Local identities are ECDSA or Ed25519; RSA private-key
                // operations are excluded from the product's TLS, so such a
                // key fails here rather than on connect.
                let signing = provider
                    .key_provider
                    .load_private_key(key.clone_key())
                    .map_err(|e| super::ClientError::Tls(format!("client key: {e}")))?;
                if signing.algorithm() == rustls::SignatureAlgorithm::RSA {
                    return Err(super::ClientError::Tls(
                        "the client key is RSA; use an ECDSA or Ed25519 key".into(),
                    ));
                }
                builder
                    .with_client_auth_cert(chain, key)
                    .map_err(|e| super::ClientError::Tls(format!("client identity: {e}")))?
            }
            None => builder.with_no_client_auth(),
        };
        // gRPC over TLS is HTTP/2 negotiated by ALPN (RFC 9113 §3.2).
        config.alpn_protocols = vec![b"h2".to_vec()];
        Ok(config)
    }
}

/// The metadata key a call names its namespace under.
pub(crate) const NAMESPACE_HEADER: &str = "x-coordinode-namespace";

impl ClientConfig {
    /// Put this client's namespace, when it has one, and its API key, when
    /// it authenticates with one, into the metadata `meta` of a call. Only a
    /// client built with TLS has a key (see [`CoordinodeClientBuilder::build`]),
    /// so the key never travels in plain text.
    pub(crate) fn attach_namespace_and_credentials(&self, meta: &mut tonic::metadata::MetadataMap) {
        if let Some(namespace) = &self.namespace {
            meta.insert(NAMESPACE_HEADER, namespace.clone());
        }
        if let Some(key) = &self.api_key {
            meta.insert(API_KEY_HEADER, key.clone());
        }
    }

    /// The statement timeout each request names, `None` for the server's.
    pub(crate) fn statement_timeout_ms(&self) -> Option<u64> {
        self.statement_timeout_ms
    }
}

/// How the client carries statements to the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transport {
    /// One persistent bidirectional session per client: statements are frames
    /// on a stream already open and authenticated, answered as cursors. The
    /// default.
    #[default]
    Session,
    /// One unary call per statement, for an environment whose proxies cannot
    /// carry a bidirectional stream.
    Unary,
}

impl ClientConfig {
    /// Returns a builder targeting the given endpoint.
    pub fn builder(endpoint: impl Into<String>) -> CoordinodeClientBuilder {
        CoordinodeClientBuilder::new(endpoint)
    }
}

/// Builder for [`super::CoordinodeClient`].
///
/// # Examples
///
/// ```no_run
/// # tokio_test::block_on(async {
/// use coordinode_client::CoordinodeClient;
///
/// let mut client = CoordinodeClient::builder("http://localhost:7080")
///     .namespace("default")
///     .debug_source_tracking(true)
///     .app_name("my-service")
///     .app_version("v1.2.3")
///     .build()
///     .await
///     .unwrap();
/// # })
/// ```
pub struct CoordinodeClientBuilder {
    pub(crate) endpoint: String,
    pub(crate) debug_source_tracking: bool,
    pub(crate) app_name: String,
    pub(crate) app_version: String,
    pub(crate) transport: Transport,
    pub(crate) immediate_reads: bool,
    pub(crate) statement_timeout_ms: Option<u64>,
    pub(crate) namespace: Option<String>,
    pub(crate) endpoints: Vec<String>,
    pub(crate) tls: Option<ClientTls>,
    pub(crate) api_key: Option<String>,
}

impl CoordinodeClientBuilder {
    /// Create a new builder targeting the given endpoint.
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            debug_source_tracking: false,
            app_name: String::new(),
            app_version: String::new(),
            transport: Transport::default(),
            immediate_reads: false,
            statement_timeout_ms: None,
            namespace: None,
            endpoints: Vec::new(),
            tls: None,
            api_key: None,
        }
    }

    /// Reach `https` endpoints over TLS as `tls` says, the endpoint built
    /// for and every one named with [`Self::endpoints`] alike: a client
    /// built with TLS reaches no `http` endpoint, so a read routed to
    /// another member and a reconnection keep the same protection.
    pub fn tls(mut self, tls: ClientTls) -> Self {
        self.tls = Some(tls);
        self
    }

    /// Authenticate with the API key `key`: every call and the session carry
    /// it, on every endpoint and after every reconnection. The server names
    /// the client by the principal it issued the key to. Send it only over
    /// TLS ([`Self::tls`]); a key on a plain-text connection is readable on
    /// the network.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Let each statement run at most `limit` on the server, counted from
    /// when the server receives it: its wait for a command place and for the
    /// state its read needs, execution and acknowledgement together. A
    /// statement that runs out ends with `DEADLINE_EXCEEDED`. Without it the
    /// server's `statement_timeout_ms` applies. A limit below a millisecond
    /// counts as one.
    pub fn statement_timeout(mut self, limit: std::time::Duration) -> Self {
        self.statement_timeout_ms =
            Some(u64::try_from(limit.as_millis()).unwrap_or(u64::MAX).max(1));
        self
    }

    /// Let statements run without a time limit of the server's: only a call
    /// deadline or a cancellation ends them.
    pub fn no_statement_timeout(mut self) -> Self {
        self.statement_timeout_ms = Some(0);
        self
    }

    /// Also reach the group through `endpoints`, members this client is
    /// permitted to use beside the one it was built for. When the client is
    /// built it measures how fast each answers; a read that may be served
    /// away from the leader ([`crate::ReadPreference::Nearest`] and the
    /// other non-primary preferences) then goes to the fastest one that
    /// answered. That member serves it if its view meets the read, and
    /// otherwise passes it once to a member that can. Endpoints that do not
    /// answer are left out; with none named, every call goes to the
    /// endpoint the client was built for.
    pub fn endpoints<I, S>(mut self, endpoints: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.endpoints = endpoints.into_iter().map(Into::into).collect();
        self
    }

    /// Work in the namespace named `name`: every call names it, and the
    /// session is bound to it when it opens. A server serves tenant data only
    /// to a client that names its namespace, however many it holds.
    pub fn namespace(mut self, name: impl Into<String>) -> Self {
        self.namespace = Some(name.into());
        self
    }

    /// Make causal reads refuse at once instead of waiting: a read whose
    /// bound the serving member does not meet yet (a follower still applying
    /// the write the read depends on) is refused with `UNAVAILABLE`, reason
    /// `READ_NOT_READY`, and the caller decides whether to retry. Without it
    /// such a read waits for its bound for as long as its call may run.
    /// Either way it is never answered from before its bound.
    pub fn immediate_reads(mut self) -> Self {
        self.immediate_reads = true;
        self
    }

    /// Choose how statements reach the server: over the persistent session
    /// (the default) or one unary call each.
    pub fn transport(mut self, transport: Transport) -> Self {
        self.transport = transport;
        self
    }

    /// Enable or disable source location tracking.
    ///
    /// When enabled, every Cypher, vector-search, and text-search call
    /// automatically attaches the caller's `file:line` to the request as gRPC
    /// metadata. The server uses this in the query advisor to surface
    /// suggestions with precise source-code context.
    ///
    /// Relies on Rust's `#[track_caller]` attribute — no macros required.
    /// Overhead: ~2 ns per call (static location read + 2 metadata inserts).
    pub fn debug_source_tracking(mut self, enabled: bool) -> Self {
        self.debug_source_tracking = enabled;
        self
    }

    /// Set the application name included in source-tracking metadata.
    pub fn app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = name.into();
        self
    }

    /// Set the application version included in source-tracking metadata.
    pub fn app_version(mut self, version: impl Into<String>) -> Self {
        self.app_version = version.into();
        self
    }

    /// Connect to the server and return a ready [`super::CoordinodeClient`].
    ///
    /// # Errors
    ///
    /// [`super::ClientError::InvalidMetadata`] for a namespace name or API
    /// key that is not header text; [`super::ClientError::Tls`] for an API
    /// key without TLS or unusable TLS material; a connection failure.
    pub async fn build(self) -> Result<super::CoordinodeClient, super::ClientError> {
        let config = self.into_config()?;
        super::CoordinodeClient::connect_with_config(config).await
    }

    /// The configuration of the client, checked before anything connects:
    /// an API key needs TLS, so no key leaves this process in plain text,
    /// not even in the probe of the endpoints.
    fn into_config(self) -> Result<ClientConfig, super::ClientError> {
        if self.api_key.is_some() && self.tls.is_none() {
            return Err(super::ClientError::Tls(
                "an API key is sent only over TLS: build the client with .tls() and https endpoints"
                    .into(),
            ));
        }
        let namespace = self
            .namespace
            .map(|name| name.parse::<tonic::metadata::AsciiMetadataValue>())
            .transpose()?;
        let api_key = self
            .api_key
            .map(|key| {
                let mut value = key.parse::<tonic::metadata::AsciiMetadataValue>()?;
                // Kept out of logs that print metadata.
                value.set_sensitive(true);
                Ok::<_, super::ClientError>(value)
            })
            .transpose()?;
        let security = match self.tls {
            Some(tls) => crate::transport::Security::Tls(std::sync::Arc::new(tls.client_config()?)),
            None => crate::transport::Security::Plaintext,
        };
        let config = ClientConfig {
            endpoint: self.endpoint.clone(),
            debug_source_tracking: self.debug_source_tracking,
            app_name: self.app_name,
            app_version: self.app_version,
            transport: self.transport,
            immediate_reads: self.immediate_reads,
            statement_timeout_ms: self.statement_timeout_ms,
            namespace,
            endpoints: self.endpoints,
            security,
            api_key,
        };
        Ok(config)
    }
}
