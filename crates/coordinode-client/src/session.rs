//! The client's persistent session: one bidirectional stream to the server,
//! with the frames it answers routed to whoever sent the request.

use core::ops::Deref;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use prost::Message as _;
use tokio::sync::Notify;
use tokio::sync::mpsc::{self, error::TrySendError};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::{Stream, StreamExt as _};

use crate::config::ClientConfig;
use crate::error::ClientError;
use crate::proto::session::session_service_client::SessionServiceClient;
use crate::proto::session::{ClientFrame, ServerFrame, SessionError, client_frame};

/// Frames queued to the server before a sender waits.
const OUTBOUND: usize = 256;

/// The requests of a session waiting for their answers, until it ends. No
/// request is added after the end: one lock decides which came first.
#[derive(Default)]
struct Requests {
    /// Where the frames answering each open request go, by request id.
    // no-std: spin::Mutex; held only to insert, remove, clone or take.
    routes: Mutex<HashMap<u64, mpsc::Sender<ServerFrame>>>,
    /// Set once, under the lock of `routes`, so no route is added after it.
    /// Read without the lock where a frame is queued.
    ended: AtomicBool,
    /// Wakes the frames waiting for room in the outbound queue at the end.
    // no-std: a list of wakers under spin::Mutex.
    wake: Notify,
}

impl Requests {
    /// Where the answers to `request_id` go; `None` when nobody waits for
    /// them.
    fn route(&self, request_id: u64) -> Option<mpsc::Sender<ServerFrame>> {
        self.routes.lock().get(&request_id).cloned()
    }

    fn have_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    /// End every waiting request, and refuse the ones that come later.
    fn end(&self) {
        let ended = {
            let mut routes = self.routes.lock();
            self.ended.store(true, Ordering::Release);
            core::mem::take(&mut *routes)
        };
        // Dropping its route ends the wait of each request.
        drop(ended);
        self.wake.notify_waiters();
    }
}

/// Ends the session's requests however its reader stops, dropped with its
/// runtime included.
struct Reader(Arc<Requests>);

impl Drop for Reader {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// One session.
pub(crate) struct SessionLink {
    out: mpsc::Sender<ClientFrame>,
    requests: Arc<Requests>,
    next_id: AtomicU64,
    /// The causal bound this client last configured on the session: the
    /// server raises the session's bound and never lowers it, so neither
    /// does this.
    causal_floor: AtomicU64,
}

impl SessionLink {
    /// Open a session on `channel` and start routing what it answers. With
    /// source tracking on, the stream names the application once; each
    /// statement then carries only where it was issued.
    pub(crate) async fn open(
        channel: crate::transport::Connection,
        config: &ClientConfig,
    ) -> Result<Arc<Self>, ClientError> {
        let (out, rx) = mpsc::channel(OUTBOUND);
        let mut request = tonic::Request::new(ReceiverStream::new(rx));
        // The session is bound to the client's namespace when it opens.
        config.attach_namespace_and_credentials(request.metadata_mut());
        if config.debug_source_tracking {
            crate::source::inject_app_metadata(request.metadata_mut(), config);
        }
        let inbound = SessionServiceClient::new(channel)
            .session(request)
            .await?
            .into_inner();
        Ok(Self::start(out, inbound))
    }

    /// The session sending its frames to `out`, answered by `inbound`, whose
    /// end is the session's.
    pub(crate) fn start(
        out: mpsc::Sender<ClientFrame>,
        mut inbound: impl Stream<Item = Result<ServerFrame, tonic::Status>> + Send + Unpin + 'static,
    ) -> Arc<Self> {
        let requests = Arc::new(Requests::default());
        let reader = Reader(Arc::clone(&requests));
        tokio::spawn(async move {
            // Ends when the server closes the session or the transport fails.
            while let Some(Ok(frame)) = inbound.next().await {
                // A frame for no open request (an unsolicited connection
                // status, an answer after its request was dropped) has nobody
                // to take it.
                if let Some(route) = reader.0.route(frame.request_id) {
                    let _ = route.send(frame).await;
                }
            }
        });
        Arc::new(Self {
            out,
            requests,
            next_id: AtomicU64::new(1),
            causal_floor: AtomicU64::new(0),
        })
    }

    /// A link with no server behind it: the frames it sends arrive on the
    /// returned receiver, queued up to `outbound`.
    #[cfg(test)]
    pub(crate) fn detached(outbound: usize) -> (Arc<Self>, mpsc::Receiver<ClientFrame>) {
        let (out, rx) = mpsc::channel(outbound);
        let link = Arc::new(Self {
            out,
            requests: Arc::default(),
            next_id: AtomicU64::new(1),
            causal_floor: AtomicU64::new(0),
        });
        (link, rx)
    }

    /// Route `frame` as a server's answer would be: `false` when no open
    /// request takes it.
    #[cfg(test)]
    pub(crate) async fn deliver(&self, frame: ServerFrame) -> bool {
        match self.requests.route(frame.request_id) {
            Some(route) => route.send(frame).await.is_ok(),
            None => false,
        }
    }

    /// How many requests still have their answers routed.
    #[cfg(test)]
    pub(crate) fn open_routes(&self) -> usize {
        self.requests.routes.lock().len()
    }

    /// Raise the session's causal bound to `after` (a commit timestamp), if
    /// it is not there yet, by a Configure sent on the stream: every command
    /// sent after it, a Begin included, then reads at or after `after`, at
    /// MAJORITY, the level a causal bound is honoured at, waiting for it as
    /// `readiness` names (refusing at once for a client that asked to,
    /// otherwise waiting within the statement's time). The answer is not
    /// awaited; the stream's order is the guarantee.
    pub(crate) async fn raise_causal_floor(
        &self,
        after: u64,
        readiness: crate::proto::replication::Readiness,
    ) -> Result<(), ClientError> {
        if after <= self.causal_floor.load(Ordering::Acquire) {
            return Ok(());
        }
        let configure = client_frame::Op::Configure(crate::proto::session::Configure {
            read_concern: Some(crate::proto::replication::ReadConcern {
                // A causal bound is honoured at MAJORITY: a LOCAL read with
                // one is refused. Zero snapshot pin and absent position leave
                // the session's own settings as they are.
                level: crate::proto::replication::ReadConcernLevel::Majority as i32,
                after_ts: after,
                after_position: None,
                readiness: readiness as i32,
                at_timestamp: 0,
            }),
            ..Default::default()
        });
        self.send(self.fresh_id(), configure).await?;
        self.causal_floor.fetch_max(after, Ordering::AcqRel);
        Ok(())
    }

    /// Whether the session takes no more requests: its answers ended, or the
    /// transport let its outbound side go.
    pub(crate) fn is_closed(&self) -> bool {
        self.out.is_closed() || self.requests.have_ended()
    }

    /// A request id no other request of the session uses, for a frame whose
    /// answer nobody waits for.
    pub(crate) fn fresh_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// A fresh request id and the receiver of the frames that answer it, up to
    /// `capacity` of them buffered before the session waits on the receiver.
    /// The receiver ends with the session.
    ///
    /// # Errors
    ///
    /// [`ClientError::SessionClosed`] when the session has ended.
    pub(crate) fn request(
        &self,
        capacity: usize,
    ) -> Result<(u64, mpsc::Receiver<ServerFrame>), ClientError> {
        let id = self.fresh_id();
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let mut routes = self.requests.routes.lock();
        // Under the lock the end is set with: a route added here is one the
        // end takes away.
        if self.requests.have_ended() {
            return Err(ClientError::SessionClosed);
        }
        routes.insert(id, tx);
        Ok((id, rx))
    }

    /// Stop routing answers to `request_id`.
    fn forget(&self, request_id: u64) {
        self.requests.routes.lock().remove(&request_id);
    }

    /// Send `op` as request `request_id`, waiting for room in the outbound
    /// queue while the session is open. Success means it was queued and may
    /// reach the server, also when the session ends at the same moment.
    ///
    /// # Errors
    ///
    /// [`ClientError::SessionClosed`] when the session ended first: the frame
    /// was not queued, and none is queued after it.
    pub(crate) async fn send(
        &self,
        request_id: u64,
        op: client_frame::Op,
    ) -> Result<(), ClientError> {
        if self.requests.have_ended() {
            return Err(ClientError::SessionClosed);
        }
        let frame = match self.out.try_send(ClientFrame {
            request_id,
            op: Some(op),
        }) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Closed(_)) => return Err(ClientError::SessionClosed),
            Err(TrySendError::Full(frame)) => frame,
        };
        // Taken before the look at the end, it is woken by one after the look.
        let ended = self.requests.wake.notified();
        if self.requests.have_ended() {
            return Err(ClientError::SessionClosed);
        }
        let room = tokio::select! {
            biased;
            () = ended => return Err(ClientError::SessionClosed),
            room = self.out.reserve() => room.map_err(|_| ClientError::SessionClosed)?,
        };
        // Room may come between the end and its wake: the frame is not
        // queued then either.
        if self.requests.have_ended() {
            return Err(ClientError::SessionClosed);
        }
        room.send(frame);
        Ok(())
    }

    /// Send `op` as request `request_id` without waiting: for a frame sent
    /// where waiting is impossible (a drop). `false` when it was not queued:
    /// the queue is full, or the session ended.
    pub(crate) fn try_send(&self, request_id: u64, op: client_frame::Op) -> bool {
        !self.requests.have_ended()
            && self
                .out
                .try_send(ClientFrame {
                    request_id,
                    op: Some(op),
                })
                .is_ok()
    }

    /// Send `op` and wait for the one frame that answers it. The operations
    /// sent this way run to their end on the server: a caller that stops
    /// waiting only lets the answer go.
    pub(crate) async fn call(&self, op: client_frame::Op) -> Result<ServerFrame, ClientError> {
        let (id, mut answers) = self.request(1)?;
        // Sent past the hold, which then has nothing to cancel.
        let _hold = Unanswered::new(self, id);
        self.send(id, op).await?;
        answers.recv().await.ok_or(ClientError::SessionClosed)
    }
}

/// One request's hold on its answer, for a caller that may stop waiting: when
/// dropped, its answer is no longer routed, and a request already sent and
/// not answered to its end is cancelled at the server, if the outbound queue
/// has room. On a full or closed stream the Cancel cannot be sent, and the
/// request's outcome stays unknown.
pub(crate) struct Unanswered<L: Deref<Target = SessionLink>> {
    link: L,
    id: u64,
    /// Whether the server may still be at work on it: sent through the hold,
    /// its answer not ended.
    cancels: bool,
}

impl<L: Deref<Target = SessionLink>> Unanswered<L> {
    /// Hold request `id` of `link`, not sent yet.
    pub(crate) fn new(link: L, id: u64) -> Self {
        Self {
            link,
            id,
            cancels: false,
        }
    }

    /// The session the request was made on.
    pub(crate) fn link(&self) -> &SessionLink {
        &self.link
    }

    /// The request's id.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Send `op` as the request.
    pub(crate) async fn send(&mut self, op: client_frame::Op) -> Result<(), ClientError> {
        self.link.send(self.id, op).await?;
        self.cancels = true;
        Ok(())
    }

    /// Its answer ended: nothing is left to cancel.
    pub(crate) fn answered(&mut self) {
        self.cancels = false;
    }
}

impl<L: Deref<Target = SessionLink>> Drop for Unanswered<L> {
    fn drop(&mut self) {
        self.link.forget(self.id);
        if self.cancels {
            let _queued = self.link.try_send(
                self.link.fresh_id(),
                client_frame::Op::Cancel(crate::proto::session::Cancel {
                    target_request_id: self.id,
                }),
            );
        }
    }
}

/// The status a session error carries: its canonical status with the typed
/// details, so a caller reads the ErrorInfo reason with `tonic_types` as on
/// any RPC.
pub(crate) fn error_status(error: SessionError) -> tonic::Status {
    match error.status {
        Some(canonical) => tonic::Status::with_details(
            tonic::Code::from_i32(canonical.code),
            canonical.message.clone(),
            canonical.encode_to_vec().into(),
        ),
        None => tonic::Status::new(tonic::Code::from_i32(error.code as i32), error.message),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
