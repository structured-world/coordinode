//! The HTTP/2 connection every call of a client takes to one endpoint.
//!
//! The generated gRPC clients, their codec and their statuses are tonic's;
//! this is the service under them in place of tonic's channel, one shared
//! HTTP/2 connection per endpoint. It differs in one point: a request whose
//! whole body is one message already in hand, which the stream's send window
//! admits at once (an ordinary unary call), has its headers and that message
//! with END_STREAM queued together before the connection writes again, so
//! both leave in one write. Through the general client the message waits for
//! its share of the window, handed out on the connection task's next turn,
//! and follows the headers in a second write.
//!
//! Every other request (a body not ready yet, larger than the window admits
//! now, or streaming) is sent as the general client sends it: a body task
//! takes window before each piece, so the peer's flow control holds the
//! sender back and both directions run at once. A call or answer dropped
//! before its stream ends resets the stream.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker, ready};

use h2::client::SendRequest;
use h2::{RecvStream, SendStream};
use http_body::Frame;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tonic::codegen::http::uri::{Authority, Scheme};
use tonic::codegen::http::{Request, Response, Uri};
use tonic::codegen::{Body as _, Bytes, StdError};

/// HTTP/2 settings of the connection, those tonic's channel used: a stream
/// and the whole connection take this much in flight before the peer must
/// grant more, frames and header lists are bounded, and at most this much is
/// buffered for a stream before its sender must wait for window.
const STREAM_WINDOW: u32 = 2 << 20;
const CONNECTION_WINDOW: u32 = 5 << 20;
const MAX_FRAME_SIZE: u32 = 16 << 10;
const MAX_HEADER_LIST_SIZE: u32 = 16 << 10;
const MAX_SEND_BUFFER: usize = 1 << 20;
const INITIAL_MAX_SEND_STREAMS: usize = 100;
const MAX_LOCAL_ERROR_RESETS: usize = 1024;

/// The largest whole message sent with its request's headers: the initial
/// stream window every HTTP/2 peer starts with (RFC 9113 6.9.2), so what
/// waits on the stream for window is never more than that.
const WITH_HEADERS_MAX: usize = 65_535;

/// How a client protects its connections, the same for every endpoint.
#[derive(Clone)]
pub(crate) enum Security {
    /// Plain text, to `http` endpoints only.
    Plaintext,
    /// TLS under this configuration, to `https` endpoints only.
    Tls(Arc<rustls::ClientConfig>),
}

impl std::fmt::Debug for Security {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Plaintext => "Plaintext",
            Self::Tls(_) => "Tls",
        })
    }
}

/// The calls of a client to one endpoint. Clones share the connection,
/// which is made when first needed and made again after it closes.
#[derive(Clone, Debug)]
pub(crate) struct Connection {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    /// As the client was given it, for errors.
    endpoint: String,
    scheme: Scheme,
    authority: Authority,
    /// The TLS every connection to the endpoint is made under; `None` for
    /// plain text.
    tls: Option<Tls>,
    /// The open connection's sender and its write gate.
    open: parking_lot::Mutex<Option<Open>>,
    /// Held while a connection is made, so callers that find none make one
    /// between them.
    connecting: tokio::sync::Mutex<()>,
}

#[derive(Clone, Debug)]
struct Open {
    sender: SendRequest<Bytes>,
    gate: Arc<WriteGate>,
}

/// The TLS of an endpoint: the connector and the name its certificate must
/// carry.
struct Tls {
    connector: tokio_rustls::TlsConnector,
    server_name: rustls::pki_types::ServerName<'static>,
}

impl std::fmt::Debug for Tls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tls")
            .field("server_name", &self.server_name)
            .finish_non_exhaustive()
    }
}

/// A request that never left this client: no connection could be made to
/// its endpoint, or the connection it was given had ended before opening its
/// stream. Wrapped in [`tonic::ConnectError`], so the call ends UNAVAILABLE.
#[derive(Debug, thiserror::Error)]
#[error("{endpoint}: {source}")]
pub(crate) struct NotSent {
    endpoint: String,
    #[source]
    source: StdError,
}

impl Connection {
    /// The calls to `endpoint` under `security`; nothing connects yet. An
    /// `http` endpoint is reached in plain text and an `https` one over TLS,
    /// and a client's security admits only its own kind: a TLS client never
    /// falls back to plain text, nor a plain-text client to unverified TLS.
    pub(crate) fn lazy(endpoint: &str, security: &Security) -> Result<Self, crate::ClientError> {
        let uri: Uri = endpoint
            .parse()
            .map_err(|e: tonic::codegen::http::uri::InvalidUri| {
                crate::ClientError::InvalidEndpoint(e.to_string())
            })?;
        let parts = uri.into_parts();
        let (Some(scheme), Some(authority)) = (parts.scheme, parts.authority) else {
            return Err(crate::ClientError::InvalidEndpoint(format!(
                "{endpoint}: a scheme and an authority are required"
            )));
        };
        let tls = match (&scheme, security) {
            (s, Security::Plaintext) if *s == Scheme::HTTP => None,
            (s, Security::Tls(config)) if *s == Scheme::HTTPS => {
                let host = unbracketed(authority.host());
                let server_name = rustls::pki_types::ServerName::try_from(host.to_owned())
                    .map_err(|e| crate::ClientError::InvalidEndpoint(format!("{endpoint}: {e}")))?;
                Some(Tls {
                    connector: tokio_rustls::TlsConnector::from(Arc::clone(config)),
                    server_name,
                })
            }
            (s, Security::Plaintext) if *s == Scheme::HTTPS => {
                return Err(crate::ClientError::InvalidEndpoint(format!(
                    "{endpoint}: an https endpoint needs the client built with TLS"
                )));
            }
            (s, Security::Tls(_)) if *s == Scheme::HTTP => {
                return Err(crate::ClientError::InvalidEndpoint(format!(
                    "{endpoint}: a client built with TLS reaches only https endpoints"
                )));
            }
            _ => {
                return Err(crate::ClientError::InvalidEndpoint(format!(
                    "{endpoint}: only http and https endpoints are supported"
                )));
            }
        };
        Ok(Self {
            shared: Arc::new(Shared {
                endpoint: endpoint.to_owned(),
                scheme,
                authority,
                tls,
                open: parking_lot::Mutex::new(None),
                connecting: tokio::sync::Mutex::new(()),
            }),
        })
    }

    /// The calls to `endpoint` under `security`, connected now.
    ///
    /// # Errors
    /// [`crate::ClientError::InvalidEndpoint`] for an endpoint that is not
    /// `http(s)://host:port` or does not match `security`;
    /// [`crate::ClientError::Connection`] when no connection to it is made.
    pub(crate) async fn connect(
        endpoint: &str,
        security: &Security,
    ) -> Result<Self, crate::ClientError> {
        let connection = Self::lazy(endpoint, security)?;
        connection.open().await.map_err(|source| {
            crate::ClientError::Connection(crate::error::ConnectionError::new(endpoint, source))
        })?;
        Ok(connection)
    }

    /// A sender of an open connection with room for a new stream, for a
    /// call: a connection that cannot be had fails the call as never sent.
    async fn ready(&self) -> Result<Open, StdError> {
        self.open().await.map_err(|source| self.not_sent(source))
    }

    /// A sender of an open connection with room for a new stream: the one
    /// open, or a new connection when there is none or it has ended. The
    /// error is why none could be had.
    async fn open(&self) -> Result<Open, StdError> {
        if let Some(open) = self.ready_open().await {
            return Ok(open);
        }
        let _connecting = self.shared.connecting.lock().await;
        // Another caller may have connected meanwhile.
        if let Some(open) = self.ready_open().await {
            return Ok(open);
        }
        let open = self.handshake().await?;
        *self.shared.open.lock() = Some(open.clone());
        let sender = open.sender.clone().ready().await?;
        Ok(Open {
            sender,
            gate: open.gate,
        })
    }

    /// The open connection's sender once it has room for a stream; `None`
    /// when there is no connection or it has ended.
    async fn ready_open(&self) -> Option<Open> {
        let open = self.shared.open.lock().clone()?;
        let sender = open.sender.ready().await.ok()?;
        Some(Open {
            sender,
            gate: open.gate,
        })
    }

    /// Test builds: from now on each call on the open connection waits,
    /// between queuing its headers and its message, until the connection
    /// tries a write.
    #[cfg(test)]
    fn await_writer_between_frames(&self) {
        if let Some(open) = self.shared.open.lock().as_ref() {
            open.gate.await_writer.store(true, Ordering::Release);
        }
    }

    /// Test builds: the writes the open connection's socket took so far,
    /// taken out of its log.
    #[cfg(test)]
    fn take_written(&self) -> Vec<Vec<u8>> {
        self.shared
            .open
            .lock()
            .as_ref()
            .map(|open| std::mem::take(&mut *open.gate.written.lock()))
            .unwrap_or_default()
    }

    fn not_sent(&self, source: StdError) -> StdError {
        Box::new(tonic::ConnectError(Box::new(NotSent {
            endpoint: self.shared.endpoint.clone(),
            source,
        })))
    }

    /// Open a connection and drive it on a task of its own until it ends.
    async fn handshake(&self) -> Result<Open, StdError> {
        let address = socket_address(&self.shared.scheme, &self.shared.authority);
        let socket = tokio::net::TcpStream::connect(address).await?;
        // Frames are written when they are whole; none waits to be merged.
        socket.set_nodelay(true)?;
        let socket = match &self.shared.tls {
            None => Io::Plain(socket),
            Some(tls) => {
                let stream = tls
                    .connector
                    .connect(tls.server_name.clone(), socket)
                    .await?;
                // HTTP/2 over TLS is spoken only once ALPN selected it
                // (RFC 9113 §3.2); a server that chose nothing or another
                // protocol is not one this client can talk to.
                if stream.get_ref().1.alpn_protocol() != Some(b"h2") {
                    return Err("the server did not negotiate HTTP/2 (ALPN h2)".into());
                }
                Io::Tls(Box::new(stream))
            }
        };
        let gate = Arc::new(WriteGate::default());
        let io = Gated {
            io: socket,
            gate: Arc::clone(&gate),
        };
        let (sender, connection) = h2::client::Builder::new()
            .initial_max_send_streams(INITIAL_MAX_SEND_STREAMS)
            .initial_window_size(STREAM_WINDOW)
            .initial_connection_window_size(CONNECTION_WINDOW)
            .max_frame_size(MAX_FRAME_SIZE)
            .max_header_list_size(MAX_HEADER_LIST_SIZE)
            .max_send_buffer_size(MAX_SEND_BUFFER)
            .max_local_error_reset_streams(Some(MAX_LOCAL_ERROR_RESETS))
            .enable_push(false)
            .handshake::<_, Bytes>(io)
            .await?;
        // How the connection ended is not needed here: a call on it fails on
        // its own stream, and the next call connects again.
        let driven = Driven {
            connection,
            gate: Arc::clone(&gate),
        };
        tokio::spawn(async move {
            let _ended = driven.await;
        });
        Ok(Open { sender, gate })
    }

    /// Send `request` and await the head of its answer.
    async fn call(
        self,
        request: Request<tonic::body::Body>,
    ) -> Result<Response<AnswerBody>, StdError> {
        let (mut parts, mut body) = request.into_parts();
        let mut target = tonic::codegen::http::uri::Parts::default();
        target.scheme = Some(self.shared.scheme.clone());
        target.authority = Some(self.shared.authority.clone());
        target.path_and_query = parts.uri.path_and_query().cloned();
        parts.uri = Uri::from_parts(target)?;
        let head = Request::from_parts(parts, ());

        // What of the body is ready now, kept in order: at most two frames
        // taken from it, then how it goes on. A body that fails before any
        // of the request is sent ends the call with its own status, sending
        // nothing. A whole one-message body is sent with its headers;
        // anything else goes to the body task, the frames taken here first.
        let (mut first, mut second) = (None, None);
        let rest = if body.is_end_stream() {
            Rest::Ended
        } else {
            match poll_once(&mut body).await {
                Poll::Pending => Rest::Body(body),
                Poll::Ready(None) => Rest::Ended,
                Poll::Ready(Some(Err(status))) => return Err(Box::new(status)),
                Poll::Ready(Some(Ok(frame))) => {
                    first = Some(frame);
                    if body.is_end_stream() {
                        Rest::Ended
                    } else {
                        match poll_once(&mut body).await {
                            Poll::Pending => Rest::Body(body),
                            Poll::Ready(None) => Rest::Ended,
                            Poll::Ready(Some(Err(status))) => return Err(Box::new(status)),
                            Poll::Ready(Some(Ok(frame))) => {
                                second = Some(frame);
                                if body.is_end_stream() {
                                    Rest::Ended
                                } else {
                                    Rest::Body(body)
                                }
                            }
                        }
                    }
                }
            }
        };
        let whole = matches!(rest, Rest::Ended);
        // The one message of a whole body, small enough to go with its
        // headers.
        let with_headers = if whole && second.is_none() {
            match first.take().map(Frame::into_data) {
                Some(Ok(data)) if data.len() <= WITH_HEADERS_MAX => Some(data),
                Some(Ok(data)) => {
                    first = Some(Frame::data(data));
                    None
                }
                Some(Err(frame)) => {
                    first = Some(frame);
                    None
                }
                None => None,
            }
        } else {
            None
        };
        let end_with_headers = whole && first.is_none() && with_headers.is_none();

        let Open { mut sender, gate } = self.ready().await?;
        let (answer, stream) = match with_headers {
            Some(data) => {
                // The connection does not write while the headers and the
                // message are queued, so both leave in one write.
                let _held = gate.hold();
                #[cfg(test)]
                let tried = gate.tried.load(Ordering::Acquire);
                let (answer, mut stream) = sender
                    .send_request(head, false)
                    .map_err(|e| self.not_sent(e.into()))?;
                #[cfg(test)]
                gate.await_writer(tried);
                // Queued on the stream as it is: HTTP/2 sends it as the
                // peer's window admits, and at most the protocol's initial
                // window waits there.
                stream.send_data(data, true)?;
                (answer, stream)
            }
            None => sender
                .send_request(head, end_with_headers)
                .map_err(|e| self.not_sent(e.into()))?,
        };

        // The body task sends what is left, if anything is: with none, the
        // stream ended with the request, and dropping its handles resets it
        // should the call go away before its answer.
        let cancel = if whole && first.is_none() && second.is_none() {
            drop(stream);
            None
        } else {
            let (cancel, cancelled) = tokio::sync::oneshot::channel();
            tokio::spawn(send_body(stream, first, second, rest, cancelled));
            Some(CancelOnDrop(Some(cancel)))
        };
        let (parts, recv) = answer.await?.into_parts();
        Ok(Response::from_parts(
            parts,
            AnswerBody {
                recv,
                data_done: false,
                _cancel: cancel,
            },
        ))
    }
}

/// The host and port to connect to for `authority`: an IPv6 literal without
/// its brackets, and, when none is named, port 80 for `http` and 443 for
/// `https` (RFC 9110 4.2.1, 4.2.2).
fn socket_address<'a>(scheme: &Scheme, authority: &'a Authority) -> (&'a str, u16) {
    let default = if *scheme == Scheme::HTTPS { 443 } else { 80 };
    (
        unbracketed(authority.host()),
        authority.port_u16().unwrap_or(default),
    )
}

/// `host` without the brackets an IPv6 literal carries in a URI.
fn unbracketed(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host)
}

/// The socket of a connection: plain text or TLS over it.
enum Io {
    Plain(tokio::net::TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<tokio::net::TcpStream>>),
}

impl AsyncRead for Io {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(io) => Pin::new(io).poll_read(cx, buf),
            Self::Tls(io) => Pin::new(io.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for Io {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(io) => Pin::new(io).poll_write(cx, buf),
            Self::Tls(io) => Pin::new(io.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(io) => Pin::new(io).poll_write_vectored(cx, bufs),
            Self::Tls(io) => Pin::new(io.as_mut()).poll_write_vectored(cx, bufs),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Plain(io) => io.is_write_vectored(),
            Self::Tls(io) => io.is_write_vectored(),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(io) => Pin::new(io).poll_flush(cx),
            Self::Tls(io) => Pin::new(io.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(io) => Pin::new(io).poll_shutdown(cx),
            Self::Tls(io) => Pin::new(io.as_mut()).poll_shutdown(cx),
        }
    }
}

/// Poll `body` for its next frame once, with the caller's waker.
async fn poll_once(
    body: &mut tonic::body::Body,
) -> Poll<Option<Result<Frame<Bytes>, tonic::Status>>> {
    std::future::poll_fn(|cx| Poll::Ready(Pin::new(&mut *body).poll_frame(cx))).await
}

/// How a request body goes on after the frames already taken from it.
enum Rest {
    /// It has ended: the last frame taken ends the stream.
    Ended,
    /// It yields more frames.
    Body(tonic::body::Body),
}

/// Send what is left of a request's body on `stream`: the frames `first`
/// and `second` taken from it already, in order, then as `rest` says, each
/// data frame only as the window admits it. Ends when the body ends, the
/// stream is reset, or `cancelled` fires (the call or its answer was
/// dropped), resetting the stream then.
async fn send_body(
    mut stream: SendStream<Bytes>,
    first: Option<Frame<Bytes>>,
    second: Option<Frame<Bytes>>,
    rest: Rest,
    mut cancelled: tokio::sync::oneshot::Receiver<()>,
) {
    let sent = async {
        let ended = matches!(rest, Rest::Ended);
        if let Some(frame) = first {
            send_frame(&mut stream, frame, ended && second.is_none()).await?;
        }
        if let Some(frame) = second {
            send_frame(&mut stream, frame, ended).await?;
        }
        let Rest::Body(mut body) = rest else {
            return Ok::<_, h2::Error>(());
        };
        loop {
            let frame = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await;
            match frame {
                None => return stream.send_data(Bytes::new(), true),
                // A body that fails resets its stream, as the general client
                // does: the peer must not take a part of it as the whole.
                Some(Err(_status)) => {
                    stream.send_reset(h2::Reason::INTERNAL_ERROR);
                    return Ok(());
                }
                Some(Ok(frame)) => {
                    let end = body.is_end_stream();
                    send_frame(&mut stream, frame, end).await?;
                    if end {
                        return Ok(());
                    }
                }
            }
        }
    };
    // A stream the peer or the connection ended takes nothing more: its
    // error has reached the answer already.
    let cancel = tokio::select! {
        biased;
        _ = &mut cancelled => true,
        _ = sent => false,
    };
    if cancel {
        stream.send_reset(h2::Reason::CANCEL);
    }
}

/// Send one frame of a request body, data in pieces the window admits.
async fn send_frame(
    stream: &mut SendStream<Bytes>,
    frame: Frame<Bytes>,
    end: bool,
) -> Result<(), h2::Error> {
    match frame.into_data() {
        Ok(mut data) => {
            if data.is_empty() {
                return if end {
                    stream.send_data(data, true)
                } else {
                    Ok(())
                };
            }
            while !data.is_empty() {
                stream.reserve_capacity(data.len());
                let granted = match std::future::poll_fn(|cx| stream.poll_capacity(cx)).await {
                    Some(granted) => granted?,
                    None => return Err(h2::Reason::CANCEL.into()),
                };
                if granted == 0 {
                    continue;
                }
                let piece = data.split_to(granted.min(data.len()));
                stream.send_data(piece, end && data.is_empty())?;
            }
            Ok(())
        }
        Err(frame) => match frame.into_trailers() {
            Ok(trailers) => stream.send_trailers(trailers),
            // Neither data nor trailers: nothing HTTP/2 carries.
            Err(_) => Ok(()),
        },
    }
}

/// Fires once when dropped: the call or its answer went away.
#[derive(Debug)]
struct CancelOnDrop(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(cancel) = self.0.take() {
            let _sent = cancel.send(());
        }
    }
}

impl tonic::codegen::Service<Request<tonic::body::Body>> for Connection {
    type Response = Response<AnswerBody>;
    type Error = StdError;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        // Each call waits for room on the connection on its own.
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<tonic::body::Body>) -> Self::Future {
        Box::pin(self.clone().call(request))
    }
}

/// An answer's body: its data as it arrives, each piece handing its share of
/// the window back, then its trailers. Dropped before its end, it resets the
/// stream (and stops the request's body task, if one runs).
pub(crate) struct AnswerBody {
    recv: RecvStream,
    data_done: bool,
    /// Stops the request's body task when dropped; `None` when the request
    /// ended with its headers or message and no task runs.
    _cancel: Option<CancelOnDrop>,
}

impl tonic::codegen::Body for AnswerBody {
    type Data = Bytes;
    type Error = h2::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, h2::Error>>> {
        if !self.data_done {
            match ready!(self.recv.poll_data(cx)) {
                Some(Ok(data)) => {
                    self.recv.flow_control().release_capacity(data.len())?;
                    return Poll::Ready(Some(Ok(Frame::data(data))));
                }
                Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                None => self.data_done = true,
            }
        }
        match ready!(self.recv.poll_trailers(cx)) {
            Ok(Some(trailers)) => Poll::Ready(Some(Ok(Frame::trailers(trailers)))),
            Ok(None) => Poll::Ready(None),
            Err(e) => Poll::Ready(Some(Err(e))),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.data_done && self.recv.is_end_stream()
    }
}

/// Holds the connection's writes back while a request's frames are being
/// queued, so frames queued together leave together. Held only for the few
/// synchronous calls that queue them; never across a wait.
///
/// Blocking the socket alone is not enough: the connection task, running on
/// another thread, may have moved the headers into its write buffer while
/// the gate was held and reach its write only after the gate opened, before
/// moving the message queued meanwhile. So a write is also put off, once,
/// when the gate was taken or let go since the connection's current turn
/// began: the connection is woken and its next turn moves everything queued
/// before writing.
#[derive(Debug, Default)]
struct WriteGate {
    holders: AtomicUsize,
    /// Counts every take and release of the gate.
    changes: AtomicUsize,
    /// `changes` when the connection's current turn began.
    turn_began: AtomicUsize,
    /// A write was put off since the last one went: the next goes.
    put_off: std::sync::atomic::AtomicBool,
    writer: parking_lot::Mutex<Option<Waker>>,
    /// Test builds: the bytes of each write the socket took, in order.
    #[cfg(test)]
    written: parking_lot::Mutex<Vec<Vec<u8>>>,
    /// Test builds: how many writes the connection has tried.
    #[cfg(test)]
    tried: AtomicUsize,
    /// Test builds: a call waits, between queuing its headers and its
    /// message, until the connection tries a write.
    #[cfg(test)]
    await_writer: std::sync::atomic::AtomicBool,
}

impl WriteGate {
    fn hold(&self) -> GateHold<'_> {
        self.holders.fetch_add(1, Ordering::AcqRel);
        self.changes.fetch_add(1, Ordering::AcqRel);
        GateHold(self)
    }

    /// The connection begins a turn.
    fn turn(&self) {
        self.turn_began
            .store(self.changes.load(Ordering::Acquire), Ordering::Release);
    }

    /// A write went.
    fn wrote(&self) {
        self.put_off.store(false, Ordering::Release);
    }

    /// Test builds: when asked to, wait (spinning, at most a second) until
    /// the connection has tried a write after `since` tries: the turn on
    /// which an ungated connection writes queued headers alone.
    #[cfg(test)]
    fn await_writer(&self, since: usize) {
        if !self.await_writer.load(Ordering::Acquire) {
            return;
        }
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while self.tried.load(Ordering::Acquire) <= since && std::time::Instant::now() < until {
            std::hint::spin_loop();
        }
    }

    /// Whether a write may go now; if not, `cx` is woken once it may.
    fn poll_open(&self, cx: &Context<'_>) -> Poll<()> {
        #[cfg(test)]
        self.tried.fetch_add(1, Ordering::AcqRel);
        if self.holders.load(Ordering::Acquire) != 0 {
            *self.writer.lock() = Some(cx.waker().clone());
            if self.holders.load(Ordering::Acquire) != 0 {
                return Poll::Pending;
            }
            // Released between the check and the registration: go on below,
            // where the change puts this write off for a new turn.
        }
        if self.changes.load(Ordering::Acquire) != self.turn_began.load(Ordering::Acquire)
            && !self.put_off.swap(true, Ordering::AcqRel)
        {
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        Poll::Ready(())
    }
}

struct GateHold<'a>(&'a WriteGate);

impl Drop for GateHold<'_> {
    fn drop(&mut self) {
        self.0.changes.fetch_add(1, Ordering::AcqRel);
        if self.0.holders.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(writer) = self.0.writer.lock().take()
        {
            writer.wake();
        }
    }
}

/// The connection's socket, its writes held back while the gate is held.
struct Gated<T> {
    io: T,
    gate: Arc<WriteGate>,
}

impl<T: AsyncRead + Unpin> AsyncRead for Gated<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for Gated<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        ready!(self.gate.poll_open(cx));
        let written = ready!(Pin::new(&mut self.io).poll_write(cx, buf))?;
        self.gate.wrote();
        #[cfg(test)]
        self.gate.written.lock().push(buf[..written].to_vec());
        Poll::Ready(Ok(written))
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        ready!(self.gate.poll_open(cx));
        let written = ready!(Pin::new(&mut self.io).poll_write_vectored(cx, bufs))?;
        self.gate.wrote();
        #[cfg(test)]
        {
            let mut taken = Vec::with_capacity(written);
            for slice in bufs {
                let left = written - taken.len();
                if left == 0 {
                    break;
                }
                taken.extend_from_slice(&slice[..left.min(slice.len())]);
            }
            self.gate.written.lock().push(taken);
        }
        Poll::Ready(Ok(written))
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

/// The connection driven turn by turn, each turn noted on its gate.
struct Driven<F> {
    connection: F,
    gate: Arc<WriteGate>,
}

impl<F: std::future::Future + Unpin> std::future::Future for Driven<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        self.gate.turn();
        Pin::new(&mut self.connection).poll(cx)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
