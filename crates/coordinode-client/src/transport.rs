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
    /// The calls to `endpoint` (`http://host:port`); nothing connects yet.
    pub(crate) fn lazy(endpoint: &str) -> Result<Self, crate::ClientError> {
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
        // A plaintext connection: no TLS is built into this client.
        if scheme != Scheme::HTTP {
            return Err(crate::ClientError::InvalidEndpoint(format!(
                "{endpoint}: only http endpoints are supported"
            )));
        }
        Ok(Self {
            shared: Arc::new(Shared {
                endpoint: endpoint.to_owned(),
                scheme,
                authority,
                open: parking_lot::Mutex::new(None),
                connecting: tokio::sync::Mutex::new(()),
            }),
        })
    }

    /// The calls to `endpoint`, connected now.
    ///
    /// # Errors
    /// [`crate::ClientError::InvalidEndpoint`] for an endpoint that is not
    /// `http://host:port`; the transport error when no connection is made.
    pub(crate) async fn connect(endpoint: &str) -> Result<Self, crate::ClientError> {
        let connection = Self::lazy(endpoint)?;
        connection
            .ready()
            .await
            .map_err(|e| crate::ClientError::from(tonic::Status::from_error(e)))?;
        Ok(connection)
    }

    /// A sender of an open connection with room for a new stream: the one
    /// open, or a new connection when there is none or it has ended.
    async fn ready(&self) -> Result<Open, StdError> {
        if let Some(open) = self.ready_open().await {
            return Ok(open);
        }
        let _connecting = self.shared.connecting.lock().await;
        // Another caller may have connected meanwhile.
        if let Some(open) = self.ready_open().await {
            return Ok(open);
        }
        let open = self
            .handshake()
            .await
            .map_err(|source| self.not_sent(source))?;
        *self.shared.open.lock() = Some(open.clone());
        let sender = open
            .sender
            .clone()
            .ready()
            .await
            .map_err(|e| self.not_sent(e.into()))?;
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
        let socket = tokio::net::TcpStream::connect(self.shared.authority.as_str()).await?;
        // Frames are written when they are whole; none waits to be merged.
        socket.set_nodelay(true)?;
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
        tokio::spawn(async move {
            let _ended = connection.await;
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

        // What of the body is ready now: a whole one-message body is sent
        // with its headers; anything else goes to the body task.
        let mut first = None;
        let mut whole = false;
        if body.is_end_stream() {
            whole = true;
        } else if let Poll::Ready(frame) = poll_once(&mut body).await {
            match frame {
                None => whole = true,
                Some(Err(status)) => return Err(Box::new(status)),
                Some(Ok(frame)) => {
                    first = Some(frame);
                    if body.is_end_stream() {
                        whole = true;
                    } else if let Poll::Ready(None) = poll_once(&mut body).await {
                        whole = true;
                    }
                }
            }
        }

        let Open { mut sender, gate } = self.ready().await?;
        let end_with_headers = whole && first.is_none();
        let (answer, stream) = {
            // The connection does not write while the headers and a message
            // sent with them are queued, so both leave in one write.
            let _held = gate.hold();
            #[cfg(test)]
            let tried = gate.tried.load(Ordering::Acquire);
            let (answer, mut stream) = sender
                .send_request(head, end_with_headers)
                .map_err(|e| self.not_sent(e.into()))?;
            #[cfg(test)]
            gate.await_writer(tried);
            if whole && let Some(frame) = first.take() {
                match frame.into_data() {
                    // Queued on the stream as it is: HTTP/2 sends it as the
                    // peer's window admits, and at most the protocol's
                    // initial window waits there.
                    Ok(data) if data.len() <= WITH_HEADERS_MAX => stream.send_data(data, true)?,
                    // Larger: the body task takes window before each piece.
                    Ok(data) => first = Some(Frame::data(data)),
                    Err(frame) => first = Some(frame),
                }
            }
            (answer, stream)
        };

        let (cancel, cancelled) = tokio::sync::oneshot::channel();
        // What is still to send: a whole body's one frame the window did not
        // admit (it ends the stream), or the frames a body yields from now on.
        let rest = (!whole).then_some(body);
        if first.is_some() || rest.is_some() {
            tokio::spawn(send_body(stream, first, rest, cancelled));
        } else {
            drop(stream);
        }
        let cancel = CancelOnDrop(Some(cancel));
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

/// Poll `body` for its next frame once, with the caller's waker.
async fn poll_once(
    body: &mut tonic::body::Body,
) -> Poll<Option<Result<Frame<Bytes>, tonic::Status>>> {
    std::future::poll_fn(|cx| Poll::Ready(Pin::new(&mut *body).poll_frame(cx))).await
}

/// Send what is left of a request's body on `stream`: `first`, then every
/// frame `rest` yields, each data frame only as the window admits it. With
/// no `rest`, `first` is the body's last frame. Ends when the body ends, the
/// stream is reset, or `cancelled` fires (the call or its answer was
/// dropped), resetting the stream then.
async fn send_body(
    mut stream: SendStream<Bytes>,
    first: Option<Frame<Bytes>>,
    rest: Option<tonic::body::Body>,
    mut cancelled: tokio::sync::oneshot::Receiver<()>,
) {
    let sent = async {
        let Some(mut body) = rest else {
            if let Some(frame) = first {
                send_frame(&mut stream, frame, true).await?;
            }
            return Ok::<_, h2::Error>(());
        };
        if let Some(frame) = first {
            send_frame(&mut stream, frame, body.is_end_stream()).await?;
            if body.is_end_stream() {
                return Ok(());
            }
        }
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
    _cancel: CancelOnDrop,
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
#[derive(Debug, Default)]
struct WriteGate {
    holders: AtomicUsize,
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
    fn hold(self: &Arc<Self>) -> GateHold {
        self.holders.fetch_add(1, Ordering::AcqRel);
        GateHold(Arc::clone(self))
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
        if self.holders.load(Ordering::Acquire) == 0 {
            return Poll::Ready(());
        }
        *self.writer.lock() = Some(cx.waker().clone());
        // Released between the check and the registration.
        if self.holders.load(Ordering::Acquire) == 0 {
            return Poll::Ready(());
        }
        Poll::Pending
    }
}

struct GateHold(Arc<WriteGate>);

impl Drop for GateHold {
    fn drop(&mut self) {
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
