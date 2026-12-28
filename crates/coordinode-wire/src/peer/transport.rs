//! Connections between nodes under one database's security context.
//!
//! Outbound, [`PeerConnections`] dials a peer expecting one identity: the
//! address is where to find it, the identity is who must answer. Inbound,
//! [`incoming`] accepts connections on a listener and hands each to the
//! server with the node identity it proved, if any, as its
//! [`PeerConnectInfo`]. Either way the identity stays bound to the live
//! connection: once the trust it was verified under changes or its
//! certificate expires, it is verified again, and a connection that no
//! longer verifies stops carrying traffic.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use coordinode_core::access::AuthenticatedPrincipal;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tonic::codegen::http;

use super::context::SecurityContext;
use super::verify::{PeerError, PeerIdentity, PeerRole, VerifiedPeer};

/// The server name a member sends when it dials a peer: on a port shared with
/// clients it selects the inter-node profile, any other name or none selects
/// the client profile (RFC 6066 §3). Under `.invalid` (RFC 6761 §6.4) it never
/// resolves and names no host a client could mean. It selects a configuration
/// only: the inter-node profile still requires a node identity, and the
/// dialing member checks the peer's identity, not this name.
pub const PEER_SERVER_NAME: &str = "peer.coordinode.invalid";

/// A peer to dial: where to find it and who it must prove to be.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PeerTarget {
    /// Where the peer listens, `host:port`; a scheme in front is ignored.
    pub addr: String,
    /// The identity the peer must prove.
    pub identity: PeerIdentity,
}

/// The node identity a connection's peer proved, kept current for the life
/// of the connection.
pub struct AuthenticatedPeer {
    context: Arc<SecurityContext>,
    chain: Vec<CertificateDer<'static>>,
    role: PeerRole,
    standing: ArcSwap<Standing>,
}

/// The outcome of the last verification and what it holds for.
struct Standing {
    /// The context's trust generation it was verified under.
    generation: u64,
    verdict: Result<VerifiedPeer, PeerError>,
    /// When the certificate stops being valid; the verdict is retaken then.
    until: Option<Instant>,
}

impl fmt::Debug for AuthenticatedPeer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let standing = self.standing.load();
        f.debug_struct("AuthenticatedPeer")
            .field("role", &self.role)
            .field("verdict", &standing.verdict)
            .finish_non_exhaustive()
    }
}

impl AuthenticatedPeer {
    /// The peer that presented `chain` (leaf first) acting as `role`,
    /// verified under `context` now.
    ///
    /// # Errors
    ///
    /// The chain establishes no node identity.
    pub fn establish(
        context: Arc<SecurityContext>,
        chain: Vec<CertificateDer<'static>>,
        role: PeerRole,
    ) -> Result<Arc<Self>, PeerError> {
        let standing = verify(&context, &chain, role);
        standing.verdict.as_ref().map_err(Clone::clone)?;
        Ok(Arc::new(Self {
            context,
            chain,
            role,
            standing: ArcSwap::from_pointee(standing),
        }))
    }

    /// The peer's identity as of now: verified again when the trust it was
    /// verified under has changed since, or its certificate has expired.
    ///
    /// # Errors
    ///
    /// The chain no longer establishes a node identity.
    pub fn identity(&self) -> Result<PeerIdentity, PeerError> {
        self.current().map(|peer| peer.identity)
    }

    /// The verified peer as of now; see [`Self::identity`].
    ///
    /// # Errors
    ///
    /// The chain no longer establishes a node identity.
    pub fn current(&self) -> Result<VerifiedPeer, PeerError> {
        let standing = self.standing.load();
        if standing.generation == self.context.generation()
            && standing.until.is_none_or(|until| Instant::now() < until)
        {
            return standing.verdict.clone();
        }
        let renewed = verify(&self.context, &self.chain, self.role);
        let verdict = renewed.verdict.clone();
        self.standing.store(Arc::new(renewed));
        verdict
    }
}

/// Verify `chain` under the context's current trust, now.
fn verify(
    context: &SecurityContext,
    chain: &[CertificateDer<'static>],
    role: PeerRole,
) -> Standing {
    let generation = context.generation();
    let verdict = match chain.split_first() {
        Some((leaf, intermediates)) => {
            context.verify_peer(leaf, intermediates, UnixTime::now(), role)
        }
        None => Err(PeerError::Chain("no certificate".to_owned())),
    };
    // A deadline past what the clock can represent is none: the trust
    // generation still rechecks it.
    let until = verdict.as_ref().ok().and_then(|peer| {
        // notAfter is the last valid second (RFC 5280 4.1.2.5): invalid
        // from the start of the next one on, measured from the exact clock
        // rather than its whole second.
        let invalid_from =
            UNIX_EPOCH.checked_add(Duration::from_secs(peer.not_after.checked_add(1)?))?;
        let left = invalid_from
            .duration_since(SystemTime::now())
            .unwrap_or_default();
        Instant::now().checked_add(left)
    });
    Standing {
        generation,
        verdict,
        until,
    }
}

/// A stream that carries traffic only while its peer still verifies.
pub struct Guarded<S> {
    inner: S,
    peer: Arc<AuthenticatedPeer>,
}

impl<S> Guarded<S> {
    fn admit(&self) -> io::Result<()> {
        self.peer
            .current()
            .map(|_| ())
            .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e))
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for Guarded<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        self.admit()?;
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Guarded<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.admit()?;
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.admit()?;
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// Why a peer could not be dialed.
#[derive(Debug, thiserror::Error)]
pub enum DialError {
    /// The address is not `host:port`.
    #[error("peer address '{addr}': {reason}")]
    Address {
        /// The address given.
        addr: String,
        /// What is wrong with it.
        reason: String,
    },
    /// The provider offers no TLS protocol version.
    #[error("peer TLS configuration: {0}")]
    Tls(#[from] rustls::Error),
}

/// How TCP keepalive probes an idle session socket: the longest it sits
/// idle before the first probe (300 s by default) and the longest between
/// probes after (1 s by default). Each only lowers what the system is
/// configured with; see [`session_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Keepalive {
    /// Idle time before the first probe.
    pub idle: Duration,
    /// Time between probes once they start.
    pub interval: Duration,
}

impl Default for Keepalive {
    fn default() -> Self {
        Self {
            idle: Duration::from_secs(300),
            interval: Duration::from_secs(1),
        }
    }
}

/// The bounds of the inter-node channel; what overruns one fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerTimeouts {
    /// A dial: the TCP connection and the TLS handshake (5 s by default).
    pub connect: Duration,
    /// One call to a peer (30 s by default). Of a call answered with a
    /// stream it bounds the wait for the stream to open.
    pub call: Duration,
    /// The TLS handshake of an accepted connection (10 s by default).
    pub handshake: Duration,
    /// Keepalive probing of a dialed connection that sits idle.
    pub keepalive: Keepalive,
}

impl Default for PeerTimeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(5),
            call: Duration::from_secs(30),
            handshake: Duration::from_secs(10),
            keepalive: Keepalive::default(),
        }
    }
}

/// One database's connections to its peers, one per peer identity, made
/// under its security context. Every service the database calls a peer on
/// shares the connection to that peer.
pub struct PeerConnections {
    context: Arc<SecurityContext>,
    timeouts: PeerTimeouts,
    // no-std: spin::Mutex; taken once per new client of a peer, never per call.
    channels: parking_lot::Mutex<HashMap<PeerIdentity, (String, tonic::transport::Channel)>>,
}

impl fmt::Debug for PeerConnections {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerConnections")
            .field("context", &self.context)
            .field("peers", &self.channels.lock().len())
            .finish()
    }
}

impl PeerConnections {
    /// Connections made under `context`, with the default timeouts.
    #[must_use]
    pub fn new(context: Arc<SecurityContext>) -> Self {
        Self {
            context,
            timeouts: PeerTimeouts::default(),
            channels: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    /// The same connections bounded by `timeouts`.
    #[must_use]
    pub fn with_timeouts(mut self, timeouts: PeerTimeouts) -> Self {
        self.timeouts = timeouts;
        self
    }

    /// The security context the connections are made under.
    #[must_use]
    pub fn context(&self) -> &Arc<SecurityContext> {
        &self.context
    }

    /// The bounds the connections are made with.
    #[must_use]
    pub fn timeouts(&self) -> PeerTimeouts {
        self.timeouts
    }

    /// The connection to `target`, made on first use and kept: it connects
    /// on the first call and reconnects by itself after a drop. A peer
    /// found at a new address gets a new connection there.
    ///
    /// # Errors
    ///
    /// The address is not `host:port`, or no TLS configuration can be built.
    pub fn channel(&self, target: &PeerTarget) -> Result<tonic::transport::Channel, DialError> {
        let mut channels = self.channels.lock();
        if let Some((addr, channel)) = channels.get(&target.identity)
            && *addr == target.addr
        {
            return Ok(channel.clone());
        }
        let channel = self.dial(target)?;
        channels.insert(
            target.identity.clone(),
            (target.addr.clone(), channel.clone()),
        );
        Ok(channel)
    }

    /// How many peers a connection is kept to.
    #[must_use]
    pub fn len(&self) -> usize {
        self.channels.lock().len()
    }

    /// Whether no connection is kept yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A new lazily connecting channel to `target`.
    fn dial(&self, target: &PeerTarget) -> Result<tonic::transport::Channel, DialError> {
        let authority = authority(&target.addr)?;
        let config = Arc::new(self.context.client_config(target.identity.clone())?);
        // The connector makes the TLS connection itself, so the endpoint
        // names plain HTTP/2: tonic would otherwise try TLS of its own.
        let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{authority}"))
            .map_err(|e| DialError::Address {
                addr: target.addr.clone(),
                reason: e.to_string(),
            })?
            .connect_timeout(self.timeouts.connect)
            .timeout(self.timeouts.call);
        Ok(endpoint.connect_with_connector_lazy(Connector {
            context: Arc::clone(&self.context),
            config,
            authority,
            keepalive: self.timeouts.keepalive,
        }))
    }
}

/// The `host:port` of `addr`, without a scheme or a path.
fn authority(addr: &str) -> Result<String, DialError> {
    let bad = |reason: &str| DialError::Address {
        addr: addr.to_owned(),
        reason: reason.to_owned(),
    };
    let rest = addr.split_once("://").map_or(addr, |(_, rest)| rest);
    let authority = rest.split('/').next().unwrap_or_default();
    let uri: http::uri::Authority = authority.parse().map_err(|_| bad("not host:port"))?;
    if uri.port_u16().is_none() {
        return Err(bad("no port"));
    }
    Ok(uri.as_str().to_owned())
}

/// Dials one peer: TCP, then TLS expecting the peer's identity.
#[derive(Clone)]
struct Connector {
    context: Arc<SecurityContext>,
    config: Arc<rustls::ClientConfig>,
    authority: String,
    keepalive: Keepalive,
}

/// An outbound connection as hyper reads and writes it.
type Outbound = hyper_util::rt::TokioIo<Guarded<tokio_rustls::client::TlsStream<TcpStream>>>;

impl tower_service::Service<http::Uri> for Connector {
    type Response = Outbound;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<Outbound>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _uri: http::Uri) -> Self::Future {
        let this = self.clone();
        Box::pin(async move {
            connect_tls(this.context, this.config, &this.authority, this.keepalive)
                .await
                .map(hyper_util::rt::TokioIo::new)
        })
    }
}

/// Connect to `authority` and complete TLS under `config`, which accepts
/// only the expected peer; the connection is guarded by that peer's
/// standing from then on.
async fn connect_tls(
    context: Arc<SecurityContext>,
    config: Arc<rustls::ClientConfig>,
    authority: &str,
    keepalive: Keepalive,
) -> io::Result<Guarded<tokio_rustls::client::TlsStream<TcpStream>>> {
    let tcp = TcpStream::connect(authority).await?;
    session_options(&tcp, keepalive)?;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    bound_unacknowledged(&tcp)?;
    // The name selects the peer's inter-node profile on a port it shares
    // with clients; the identity check does not read it.
    let name = ServerName::try_from(PEER_SERVER_NAME)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let tls = tokio_rustls::TlsConnector::from(config)
        .connect(name, tcp)
        .await?;
    negotiated_h2(tls.get_ref().1.alpn_protocol())?;
    let chain = tls
        .get_ref()
        .1
        .peer_certificates()
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    let peer = AuthenticatedPeer::establish(context, chain, PeerRole::Server)
        .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e))?;
    Ok(Guarded { inner: tls, peer })
}

/// Admission to the peer services of one group's member beyond consensus
/// (segment transfer, write routing): who may call them, and what a call to
/// another member carries so that member admits it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot admit peers to a member's services",
    label = "not a peer admission",
    note = "the consensus layer's admission of a member implements it"
)]
pub trait PeerAdmission: Send + Sync {
    /// Admit the caller of a peer service on the connection `info`
    /// describes: a node whose identity is bound to a member of the group
    /// and of this deployment, in any role. Returns that member's id.
    ///
    /// # Errors
    ///
    /// The refusal to answer the call with.
    fn admit_peer(
        &self,
        info: Option<&PeerConnectInfo>,
        metadata: &tonic::metadata::MetadataMap,
    ) -> Result<u64, tonic::Status>;

    /// Mark a call to another member so that member can admit it.
    fn stamp(&self, metadata: &mut tonic::metadata::MetadataMap);
}

/// What a server knows about the connection a request arrived on.
#[derive(Debug, Clone)]
pub struct PeerConnectInfo {
    /// The address the connection came from.
    pub remote: Option<SocketAddr>,
    /// The node the connection authenticated as, `None` for a client.
    pub node: Option<Arc<AuthenticatedPeer>>,
    /// A client's TLS connection, with the certificates the client profile
    /// verified, as tonic describes a TLS connection; `None` for a node or a
    /// plain-text client. A server puts it where `Request::peer_certs` reads.
    pub client_tls:
        Option<tonic::transport::server::TlsConnectInfo<tonic::transport::server::TcpConnectInfo>>,
    /// The principal the client's verified certificate established when the
    /// connection was accepted, with that certificate as its basis; `None`
    /// for a node, a client that presented no certificate, or one whose
    /// certificate names no principal where certificates are optional.
    pub client: Option<Arc<AuthenticatedPrincipal>>,
}

/// The node connections a listener has accepted and that are still open,
/// which its owner can close at once when the member's consensus stops: a
/// node's connection then carries nothing the member still serves, and its
/// peer, still running, would keep it open. Client connections are not
/// here; they drain as the server drains them.
#[derive(Clone, Default)]
pub struct NodeConnections {
    inner: Arc<parking_lot::Mutex<NodeSet>>,
}

#[derive(Default)]
struct NodeSet {
    /// Set once by [`NodeConnections::close`]: a connection accepted later
    /// is closed instead of served.
    closed: bool,
    next: u64,
    /// A control handle of each open node connection's socket, and its stop.
    live: std::collections::HashMap<u64, (socket2::Socket, Arc<Stop>)>,
}

/// One node connection's stop: set by [`NodeConnections::close`], it ends
/// the connection's reads, a read already waiting included. Shutting the
/// socket down tells the peer, but does not wake a read waiting on it on
/// every platform (Windows signals no readiness for its own SD_RECEIVE).
#[derive(Default)]
struct Stop {
    stopped: core::sync::atomic::AtomicBool,
    reader: futures_util::task::AtomicWaker,
}

impl Stop {
    fn stop(&self) {
        self.stopped
            .store(true, core::sync::atomic::Ordering::Release);
        self.reader.wake();
    }

    /// Whether the connection was stopped, with `cx` registered first to be
    /// woken when it is, so a stop between the check and the read is seen.
    fn stopped(&self, cx: &Context<'_>) -> bool {
        self.reader.register(cx.waker());
        self.stopped.load(core::sync::atomic::Ordering::Acquire)
    }
}

impl NodeConnections {
    /// Close every open node connection, and every one accepted after this:
    /// their reads and writes end, pending ones included. Once only; later
    /// calls find nothing to close.
    pub fn close(&self) {
        let live = {
            let mut set = self.inner.lock();
            set.closed = true;
            core::mem::take(&mut set.live)
        };
        for (_, (socket, stop)) in live {
            stop.stop();
            // A socket the peer closed already refuses; nothing is left then.
            if let Err(e) = socket.shutdown(std::net::Shutdown::Both) {
                tracing::debug!(error = %e, "closing a node connection");
            }
        }
    }

    /// Register `tcp`, the socket of a node connection just authenticated;
    /// `None`, with the socket closed, once the connections are closed.
    fn register(&self, tcp: &TcpStream) -> io::Result<Option<NodeRegistration>> {
        let control = socket2::SockRef::from(tcp).try_clone()?;
        let mut set = self.inner.lock();
        if set.closed {
            drop(set);
            if let Err(e) = control.shutdown(std::net::Shutdown::Both) {
                tracing::debug!(error = %e, "closing a node connection accepted late");
            }
            return Ok(None);
        }
        let id = set.next;
        set.next += 1;
        let stop = Arc::new(Stop::default());
        set.live.insert(id, (control, Arc::clone(&stop)));
        Ok(Some(NodeRegistration {
            set: self.clone(),
            id,
            stop,
        }))
    }
}

/// A node connection's place in its listener's [`NodeConnections`], given
/// up when the connection is dropped.
pub struct NodeRegistration {
    set: NodeConnections,
    id: u64,
    stop: Arc<Stop>,
}

impl Drop for NodeRegistration {
    fn drop(&mut self) {
        // The control handle closes with it; the connection is closed by its
        // own stream, which is being dropped.
        self.set.inner.lock().live.remove(&self.id);
    }
}

/// One accepted connection.
pub enum InboundStream {
    /// A node, authenticated by its node identity, with its place among the
    /// listener's node connections.
    Node(
        Guarded<tokio_rustls::server::TlsStream<TcpStream>>,
        Option<SocketAddr>,
        NodeRegistration,
    ),
    /// A client over TLS, with an ordinary certificate or none, and the
    /// identity its certificate established, if any.
    ClientTls(
        tokio_rustls::server::TlsStream<TcpStream>,
        Option<SocketAddr>,
        Option<Arc<AuthenticatedPrincipal>>,
    ),
    /// A client in plain text, on a port that accepts it.
    ClientPlain(TcpStream, Option<SocketAddr>),
}

impl tonic::transport::server::Connected for InboundStream {
    type ConnectInfo = PeerConnectInfo;

    fn connect_info(&self) -> PeerConnectInfo {
        match self {
            Self::Node(stream, remote, _) => PeerConnectInfo {
                remote: *remote,
                node: Some(Arc::clone(&stream.peer)),
                client_tls: None,
                client: None,
            },
            Self::ClientTls(stream, remote, client) => PeerConnectInfo {
                remote: *remote,
                node: None,
                client_tls: Some(tonic::transport::server::Connected::connect_info(stream)),
                client: client.clone(),
            },
            Self::ClientPlain(_, remote) => PeerConnectInfo {
                remote: *remote,
                node: None,
                client_tls: None,
                client: None,
            },
        }
    }
}

impl AsyncRead for InboundStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Node(s, _, registration) => {
                if registration.stop.stopped(cx) {
                    return Poll::Ready(Err(io::Error::from(io::ErrorKind::ConnectionAborted)));
                }
                Pin::new(s).poll_read(cx, buf)
            }
            Self::ClientTls(s, _, _) => Pin::new(s).poll_read(cx, buf),
            Self::ClientPlain(s, _) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for InboundStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Node(s, _, _) => Pin::new(s).poll_write(cx, buf),
            Self::ClientTls(s, _, _) => Pin::new(s).poll_write(cx, buf),
            Self::ClientPlain(s, _) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Node(s, _, _) => Pin::new(s).poll_flush(cx),
            Self::ClientTls(s, _, _) => Pin::new(s).poll_flush(cx),
            Self::ClientPlain(s, _) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Node(s, _, _) => Pin::new(s).poll_shutdown(cx),
            Self::ClientTls(s, _, _) => Pin::new(s).poll_shutdown(cx),
            Self::ClientPlain(s, _) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

/// How a port shared with clients serves them; nodes reach the same port
/// under the inter-node profile.
#[derive(Clone)]
pub enum ClientProfile {
    /// Clients in plain text: no server certificate is configured for them,
    /// so a client offering TLS is refused. Never a node: an inter-node
    /// service finds no node identity on such a connection.
    Plaintext,
    /// Clients over TLS under this configuration, built from the client
    /// certificate and client trust, never from the node identity.
    Tls(ClientTls),
}

/// The client profile's TLS for the ports serving clients: one certificate,
/// one client certificate verifier shared by the gRPC and HTTP
/// configurations, and the trust a verified certificate's principal is read
/// under, all built from the same roots and policy so they cannot disagree.
#[derive(Clone)]
pub struct ClientTls {
    /// The gRPC configuration (ALPN `h2`).
    grpc: Arc<rustls::ServerConfig>,
    /// The HTTP configuration (ALPN `h2` and `http/1.1`).
    http: Arc<rustls::ServerConfig>,
    certificates: ClientCertificates,
}

/// Which client certificates a client profile verifies, and against which
/// CA certificates.
#[derive(Debug, Clone)]
pub enum ClientCertificatePolicy {
    /// None: clients connect without one, and none has a principal.
    NotVerified,
    /// Verified against these CAs when presented; a client may connect
    /// without one.
    Optional(Vec<CertificateDer<'static>>),
    /// Required, and verified against these CAs.
    Required(Vec<CertificateDer<'static>>),
}

impl ClientTls {
    /// The client profile presenting `credentials` and verifying client
    /// certificates as `policy` says. With `nodes`, a certificate proving a
    /// node identity under that context's trust is refused as a client's.
    ///
    /// # Errors
    ///
    /// The host selected no provider, a CA certificate is not a usable
    /// anchor, or the configuration cannot be built.
    pub fn new(
        credentials: &crate::tls::ClientCredentials,
        policy: ClientCertificatePolicy,
        nodes: Option<&Arc<SecurityContext>>,
    ) -> Result<Self, crate::tls::TlsError> {
        let (roots, required) = match policy {
            ClientCertificatePolicy::NotVerified => (None, false),
            ClientCertificatePolicy::Optional(roots) => (Some(roots), false),
            ClientCertificatePolicy::Required(roots) => (Some(roots), true),
        };
        let (verifier, certificates) = match roots {
            None => (None, ClientCertificates::NotVerified),
            Some(roots) => {
                let provider = crate::tls::selected_provider()?;
                let trust = super::client::ClientTrust::new(&roots, &provider).map_err(|e| {
                    crate::tls::TlsError::TrustAnchor(rustls::Error::General(e.to_string()))
                })?;
                let verifier = crate::tls::client_verifier(roots, required)?;
                let verifier = match nodes {
                    Some(nodes) => nodes.refusing_node_identities(verifier),
                    None => verifier,
                };
                let trust = Arc::new(trust);
                let certificates = if required {
                    ClientCertificates::Required(trust)
                } else {
                    ClientCertificates::Optional(trust)
                };
                (Some(verifier), certificates)
            }
        };
        let config = |protocols| {
            crate::tls::client_server_config(credentials, verifier.clone(), protocols).map(Arc::new)
        };
        Ok(Self {
            grpc: config(crate::tls::ClientProtocols::Grpc)?,
            http: config(crate::tls::ClientProtocols::Http)?,
            certificates,
        })
    }

    /// The HTTP configuration, for a port serving HTTP clients.
    #[must_use]
    pub fn http_config(&self) -> &rustls::ServerConfig {
        &self.http
    }

    /// Whether client certificates are verified.
    #[must_use]
    pub fn verifies_clients(&self) -> bool {
        !matches!(self.certificates, ClientCertificates::NotVerified)
    }
}

/// What a client profile does with client certificates. A verified
/// certificate's principal is read under the trust once, as the connection
/// is accepted; a chain that no longer verifies then refuses the connection
/// under either profile.
#[derive(Debug, Clone)]
pub(crate) enum ClientCertificates {
    /// None are verified, and no client has a principal.
    NotVerified,
    /// Verified when presented: a client without one, or with one naming no
    /// usable subject, is served without a principal.
    Optional(Arc<super::client::ClientTrust>),
    /// Required: TLS refuses a client without one, and a certificate naming
    /// no usable subject refuses the connection.
    Required(Arc<super::client::ClientTrust>),
}

impl fmt::Debug for ClientTls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientTls")
            .field("certificates", &self.certificates)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for ClientProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plaintext => f.write_str("Plaintext"),
            Self::Tls(_) => f.write_str("Tls"),
        }
    }
}

/// How a listener accepts connections.
#[derive(Debug, Clone)]
pub struct Accept {
    /// The client profile of a port shared with clients; `None` for a
    /// listener only nodes reach.
    pub clients: Option<ClientProfile>,
    /// How long an accepted connection has to complete its TLS handshake.
    pub handshake_timeout: Duration,
    /// Keepalive probing of an accepted connection that sits idle.
    pub keepalive: Keepalive,
}

/// The server configurations a listener selects between from the ClientHello.
struct Profiles {
    /// The inter-node profile; `None` on a server with no node identity.
    nodes: Option<Arc<rustls::ServerConfig>>,
    clients: Option<ClientProfile>,
}

/// Which configuration a ClientHello selects.
enum Selected {
    Node(Arc<rustls::ServerConfig>),
    Client(ClientTls),
}

impl Profiles {
    /// The configuration for a ClientHello naming `server_name`: the reserved
    /// peer name selects the inter-node profile, anything else the client
    /// profile (RFC 6066 §3). A listener only nodes reach serves every
    /// connection under the inter-node profile, which then requires the node
    /// identity anyway.
    fn select(&self, server_name: Option<&str>) -> io::Result<Selected> {
        let peer = server_name.is_some_and(|name| name.eq_ignore_ascii_case(PEER_SERVER_NAME));
        match (&self.nodes, &self.clients) {
            (Some(nodes), None) => Ok(Selected::Node(Arc::clone(nodes))),
            (Some(nodes), Some(_)) if peer => Ok(Selected::Node(Arc::clone(nodes))),
            (_, Some(ClientProfile::Tls(clients))) => Ok(Selected::Client(clients.clone())),
            (_, Some(ClientProfile::Plaintext)) => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "TLS from a client on a port that serves clients in plain text",
            )),
            (None, None) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a listener with neither a node nor a client profile",
            )),
        }
    }
}

/// Connections whose handshake has completed and the server has not taken
/// yet; the accept loop waits for room.
const ACCEPT_QUEUE: usize = 64;

/// The first byte of a TLS handshake record (RFC 8446 5.1, ContentType
/// handshake(22)).
const TLS_HANDSHAKE: u8 = 22;

/// Options every session socket gets, accepted or dialed: no Nagle delay on
/// small requests and replies, and TCP keepalive, so a peer that vanished
/// without closing (a crash, a dropped route) is found within minutes rather
/// than the system's default two hours. Probing starts after at most
/// `keepalive.idle` and repeats at most every `keepalive.interval`; a system
/// configured to probe sooner keeps its own timing.
///
/// # Errors
///
/// An option the socket refuses.
pub fn session_options(tcp: &TcpStream, keepalive: Keepalive) -> io::Result<()> {
    tcp.set_nodelay(true)?;
    let sock = socket2::SockRef::from(tcp);
    sock.set_keepalive(true)?;
    let probing = socket2::TcpKeepalive::new();
    // Where the system's timing can be read it is only lowered; elsewhere
    // the bounds are set as they are.
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    let probing = probing
        .with_time(sock.tcp_keepalive_time()?.min(keepalive.idle))
        .with_interval(sock.tcp_keepalive_interval()?.min(keepalive.interval));
    #[cfg(windows)]
    let probing = probing
        .with_time(keepalive.idle)
        .with_interval(keepalive.interval);
    sock.set_tcp_keepalive(&probing)
}

/// Give a connection dialed to a peer up once what was sent on it stays
/// unacknowledged for as long as keepalive takes to give an idle one up.
/// Keepalive does not probe while data is under way, and the system's own
/// limit on retransmission is some fifteen minutes; a call that waits on a
/// peer without a deadline, as a snapshot does, would hold its pinned store
/// that long after the peer vanished. A system bound that is sooner is kept.
///
/// Not for a client's connection: this bound also counts the time a peer that
/// is there leaves its receive window shut, which a client reading a long
/// result slowly may do.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn bound_unacknowledged(tcp: &TcpStream) -> io::Result<()> {
    let sock = socket2::SockRef::from(tcp);
    // The kernel caps all three; the sum is far within a Duration.
    let silent = sock.tcp_keepalive_time()?
        + sock.tcp_keepalive_interval()? * sock.tcp_keepalive_retries()?;
    if sock.tcp_user_timeout()?.is_none_or(|bound| bound > silent) {
        sock.set_tcp_user_timeout(Some(silent))?;
    }
    Ok(())
}

/// The connections arriving on `listener`, for `Server::serve_with_incoming`:
/// nodes authenticated under `context`'s inter-node profile, clients under
/// `accept`'s client profile, each connection's profile selected from its
/// ClientHello. A server with no node identity passes no `context` and serves
/// clients only. A connection that fails its handshake is dropped and logged;
/// the stream never ends on its own, and dropping it stops accepting and
/// releases the listener.
///
/// # Errors
///
/// The inter-node server configuration cannot be built, or the listener has
/// neither a node identity nor a client profile.
pub fn incoming(
    listener: TcpListener,
    context: Option<&Arc<SecurityContext>>,
    accept: Accept,
) -> Result<Incoming, rustls::Error> {
    let nodes = match context {
        Some(context) => Some(Arc::new(context.server_config()?)),
        None => None,
    };
    if nodes.is_none() && accept.clients.is_none() {
        return Err(rustls::Error::General(
            "a listener with neither a node identity nor a client profile".into(),
        ));
    }
    let profiles = Arc::new(Profiles {
        nodes,
        clients: accept.clients.clone(),
    });
    let (tx, rx) = tokio::sync::mpsc::channel(ACCEPT_QUEUE);
    let context = context.map(Arc::clone);
    let nodes = NodeConnections::default();
    let accepted_nodes = nodes.clone();
    let task = tokio::spawn(async move {
        loop {
            let accepted = tokio::select! {
                () = tx.closed() => break,
                accepted = listener.accept() => accepted,
            };
            let (tcp, remote) = match accepted {
                Ok(pair) => pair,
                Err(e) => {
                    // Out of descriptors and the like: back off rather than
                    // spin, as the stock TCP acceptor does.
                    tracing::warn!(error = %e, "accepting a connection");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            };
            let tx = tx.clone();
            let profiles = Arc::clone(&profiles);
            let context = context.clone();
            let bound = accept.handshake_timeout;
            let keepalive = accept.keepalive;
            let nodes = accepted_nodes.clone();
            tokio::spawn(async move {
                let handshake = authenticate(tcp, (remote, keepalive), &profiles, context, &nodes);
                match tokio::time::timeout(bound, handshake).await {
                    Ok(Ok(Some(stream))) => {
                        // A closed queue means the server stopped.
                        let _ = tx.send(stream).await;
                    }
                    // A node connection that arrived after the node
                    // connections were closed: closed too, not served.
                    Ok(Ok(None)) => tracing::debug!(%remote, "node connection after close"),
                    Ok(Err(e)) => {
                        metrics::counter!("coordinode_peer_connections_refused_total").increment(1);
                        tracing::warn!(%remote, error = %e, "connection refused");
                    }
                    Err(_) => tracing::debug!(%remote, "handshake timed out"),
                }
            });
        }
    });
    Ok(Incoming { rx, task, nodes })
}

/// HTTP/2 over TLS is spoken only once ALPN selected `h2` (RFC 9113 §3.2);
/// rustls lets a handshake without ALPN complete, so a gRPC connection
/// checks the outcome before it carries any frame.
fn negotiated_h2(protocol: Option<&[u8]>) -> io::Result<()> {
    if protocol == Some(b"h2".as_slice()) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the TLS handshake did not negotiate h2",
        ))
    }
}

/// Authenticate one accepted connection under the profile its ClientHello
/// selects; `None` for a node connection that arrived once `nodes` were
/// closed, which is closed rather than served.
async fn authenticate(
    tcp: TcpStream,
    (remote, keepalive): (SocketAddr, Keepalive),
    profiles: &Profiles,
    context: Option<Arc<SecurityContext>>,
    nodes: &NodeConnections,
) -> io::Result<Option<InboundStream>> {
    session_options(&tcp, keepalive)?;
    if matches!(profiles.clients, Some(ClientProfile::Plaintext)) {
        let mut first = [0u8; 1];
        let read = tcp.peek(&mut first).await?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if first[0] != TLS_HANDSHAKE {
            return Ok(Some(InboundStream::ClientPlain(tcp, Some(remote))));
        }
    }
    let start =
        tokio_rustls::LazyConfigAcceptor::new(rustls::server::Acceptor::default(), tcp).await?;
    match profiles.select(start.client_hello().server_name())? {
        Selected::Client(clients) => {
            let tls = start.into_stream(Arc::clone(&clients.grpc)).await?;
            negotiated_h2(tls.get_ref().1.alpn_protocol())?;
            let connection = tls.get_ref().1;
            let client = client_identity(
                &clients.certificates,
                connection.peer_certificates(),
                connection.handshake_kind(),
            )?;
            Ok(Some(InboundStream::ClientTls(tls, Some(remote), client)))
        }
        Selected::Node(config) => {
            let tls = start.into_stream(config).await?;
            negotiated_h2(tls.get_ref().1.alpn_protocol())?;
            let context = context.ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "no node identity to admit")
            })?;
            // The inter-node profile requires a certificate, so a completed
            // handshake has one; verifying it again here yields the identity
            // the connection carries.
            let chain = tls
                .get_ref()
                .1
                .peer_certificates()
                .map(<[_]>::to_vec)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::PermissionDenied, "no node certificate")
                })?;
            let peer = AuthenticatedPeer::establish(context, chain, PeerRole::Client)
                .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e))?;
            let Some(registration) = nodes.register(tls.get_ref().0)? else {
                return Ok(None);
            };
            Ok(Some(InboundStream::Node(
                Guarded { inner: tls, peer },
                Some(remote),
                registration,
            )))
        }
    }
}

/// The principal the client chain `chain` proves under `certificates`, read
/// once as its connection is accepted after a `handshake`: `None` for a
/// client without a certificate where none is required, or whose certificate
/// names no usable subject where it is optional.
///
/// # Errors
///
/// The chain does not verify, under either profile; or a required
/// certificate is missing or names no usable subject.
fn client_identity(
    certificates: &ClientCertificates,
    chain: Option<&[CertificateDer<'static>]>,
    handshake: Option<rustls::HandshakeKind>,
) -> io::Result<Option<Arc<AuthenticatedPrincipal>>> {
    use super::client::{ClientHandshake, ClientIdentityError};
    let refused = |e: ClientIdentityError| io::Error::new(io::ErrorKind::PermissionDenied, e);
    let (trust, required) = match certificates {
        ClientCertificates::NotVerified => return Ok(None),
        ClientCertificates::Optional(trust) => (trust, false),
        ClientCertificates::Required(trust) => (trust, true),
    };
    let Some(chain) = chain else {
        return if required {
            Err(refused(ClientIdentityError::Chain("no certificate".into())))
        } else {
            Ok(None)
        };
    };
    let handshake = match handshake {
        Some(rustls::HandshakeKind::Full | rustls::HandshakeKind::FullWithHelloRetryRequest) => {
            ClientHandshake::VerifiedNow
        }
        _ => ClientHandshake::Resumed,
    };
    match trust.identify(chain, UnixTime::now(), handshake) {
        Ok(client) => Ok(Some(Arc::new(client))),
        Err(e @ ClientIdentityError::Chain(_)) => Err(refused(e)),
        Err(e) if required => Err(refused(e)),
        Err(e) => {
            tracing::debug!(error = %e, "an optional client certificate names no principal");
            Ok(None)
        }
    }
}

/// Authenticated connections arriving on a listener; see [`incoming`].
pub struct Incoming {
    rx: tokio::sync::mpsc::Receiver<InboundStream>,
    task: tokio::task::JoinHandle<()>,
    nodes: NodeConnections,
}

impl Incoming {
    /// The node connections this listener accepted, for closing them when
    /// the member's consensus stops. Cheap to clone; valid after the stream
    /// is handed to the server.
    pub fn node_connections(&self) -> NodeConnections {
        self.nodes.clone()
    }
}

impl futures_util::Stream for Incoming {
    type Item = io::Result<InboundStream>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().rx.poll_recv(cx).map(|next| next.map(Ok))
    }
}

impl Drop for Incoming {
    fn drop(&mut self) {
        // The loop also ends once it sees the queue closed; aborting releases
        // the listener at once, so a restart can bind the port again.
        self.task.abort();
    }
}

#[cfg(test)]
mod tests;
