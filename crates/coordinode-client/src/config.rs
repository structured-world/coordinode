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

    /// A causal read's probe allowance on the serving member; `None` waits
    /// for its bound for as long as the call may run.
    pub(crate) readiness_probe: Option<std::time::Duration>,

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
}

/// The metadata key a call names its namespace under.
pub(crate) const NAMESPACE_HEADER: &str = "x-coordinode-namespace";

impl ClientConfig {
    /// Name this client's namespace in `meta`, when it has one.
    pub(crate) fn name_namespace(&self, meta: &mut tonic::metadata::MetadataMap) {
        if let Some(namespace) = &self.namespace {
            meta.insert(NAMESPACE_HEADER, namespace.clone());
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
    pub(crate) readiness_probe: Option<std::time::Duration>,
    pub(crate) statement_timeout_ms: Option<u64>,
    pub(crate) namespace: Option<String>,
    pub(crate) endpoints: Vec<String>,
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
            readiness_probe: None,
            statement_timeout_ms: None,
            namespace: None,
            endpoints: Vec::new(),
        }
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

    /// Make causal reads probes: a read whose bound the serving member does
    /// not meet yet (a follower still applying the write the read depends
    /// on) waits at most `allowance`, then is refused with `UNAVAILABLE`,
    /// reason `READ_NOT_READY`, at once for zero, and the caller decides
    /// whether to retry. Without it such a read waits for its bound for as
    /// long as its call may run. Either way it is never answered from before
    /// its bound.
    pub fn readiness_probe(mut self, allowance: std::time::Duration) -> Self {
        self.readiness_probe = Some(allowance);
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
    /// [`super::ClientError::InvalidMetadata`] for a namespace name that is
    /// not header text; a connection failure.
    pub async fn build(self) -> Result<super::CoordinodeClient, super::ClientError> {
        let namespace = self
            .namespace
            .map(|name| name.parse::<tonic::metadata::AsciiMetadataValue>())
            .transpose()?;
        let config = ClientConfig {
            endpoint: self.endpoint.clone(),
            debug_source_tracking: self.debug_source_tracking,
            app_name: self.app_name,
            app_version: self.app_version,
            transport: self.transport,
            readiness_probe: self.readiness_probe,
            statement_timeout_ms: self.statement_timeout_ms,
            namespace,
            endpoints: self.endpoints,
        };
        super::CoordinodeClient::connect_with_config(config).await
    }
}
