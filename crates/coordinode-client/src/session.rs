//! The client's persistent session: one bidirectional stream to the server,
//! with the frames it answers routed to whoever sent the request.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use prost::Message as _;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::{Stream, StreamExt as _};

use crate::config::ClientConfig;
use crate::error::ClientError;
use crate::proto::session::session_service_client::SessionServiceClient;
use crate::proto::session::{ClientFrame, ServerFrame, SessionError, client_frame};

/// Frames queued to the server before a sender waits.
const OUTBOUND: usize = 256;

/// One open session.
pub(crate) struct SessionLink {
    out: mpsc::Sender<ClientFrame>,
    /// Where the frames answering each open request go, by request id.
    // no-std: spin::Mutex; held only to insert, remove or clone one sender.
    routes: Arc<Mutex<HashMap<u64, mpsc::Sender<ServerFrame>>>>,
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
        let routes: Arc<Mutex<HashMap<u64, mpsc::Sender<ServerFrame>>>> = Arc::default();
        let reader_routes = Arc::clone(&routes);
        tokio::spawn(async move {
            // Ends when the server closes the session or the transport fails.
            while let Some(Ok(frame)) = inbound.next().await {
                let route = reader_routes.lock().get(&frame.request_id).cloned();
                // A frame for no open request (an unsolicited connection
                // status, an answer after its request was dropped) has nobody
                // to take it.
                if let Some(route) = route {
                    let _ = route.send(frame).await;
                }
            }
            // Closing every route ends every waiting request.
            reader_routes.lock().clear();
        });
        Arc::new(Self {
            out,
            routes,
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
            routes: Arc::default(),
            next_id: AtomicU64::new(1),
            causal_floor: AtomicU64::new(0),
        });
        (link, rx)
    }

    /// Route `frame` as a server's answer would be: `false` when no open
    /// request takes it.
    #[cfg(test)]
    pub(crate) async fn deliver(&self, frame: ServerFrame) -> bool {
        let route = self.routes.lock().get(&frame.request_id).cloned();
        match route {
            Some(route) => route.send(frame).await.is_ok(),
            None => false,
        }
    }

    /// How many requests still have their answers routed.
    #[cfg(test)]
    pub(crate) fn open_routes(&self) -> usize {
        self.routes.lock().len()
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

    /// Whether the session has ended.
    pub(crate) fn is_closed(&self) -> bool {
        self.out.is_closed()
    }

    /// A request id no other request of the session uses, for a frame whose
    /// answer nobody waits for.
    pub(crate) fn fresh_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// A fresh request id and the receiver of the frames that answer it, up to
    /// `capacity` of them buffered before the session waits on the receiver.
    pub(crate) fn request(&self, capacity: usize) -> (u64, mpsc::Receiver<ServerFrame>) {
        let id = self.fresh_id();
        let (tx, rx) = mpsc::channel(capacity.max(1));
        self.routes.lock().insert(id, tx);
        (id, rx)
    }

    /// Stop routing answers to `request_id`.
    pub(crate) fn forget(&self, request_id: u64) {
        self.routes.lock().remove(&request_id);
    }

    /// Send `op` as request `request_id`.
    pub(crate) async fn send(
        &self,
        request_id: u64,
        op: client_frame::Op,
    ) -> Result<(), ClientError> {
        self.out
            .send(ClientFrame {
                request_id,
                op: Some(op),
            })
            .await
            .map_err(|_| ClientError::SessionClosed)
    }

    /// Send `op` as request `request_id` without waiting: for a frame sent
    /// where waiting is impossible (a drop). `false` when it could not be
    /// queued.
    pub(crate) fn try_send(&self, request_id: u64, op: client_frame::Op) -> bool {
        self.out
            .try_send(ClientFrame {
                request_id,
                op: Some(op),
            })
            .is_ok()
    }

    /// Send `op` and wait for the one frame that answers it.
    pub(crate) async fn call(&self, op: client_frame::Op) -> Result<ServerFrame, ClientError> {
        let (id, mut answers) = self.request(1);
        let sent = self.send(id, op).await;
        let answer = match sent {
            Ok(()) => answers.recv().await.ok_or(ClientError::SessionClosed),
            Err(e) => Err(e),
        };
        self.forget(id);
        answer
    }
}

/// One request's hold on its answer, for a caller that may stop waiting: when
/// dropped, its answer is no longer routed, and a request already sent and
/// not answered to its end is cancelled at the server, if the outbound queue
/// has room. On a full or closed stream the Cancel cannot be sent, and the
/// request's outcome stays unknown.
pub(crate) struct Unanswered<'a> {
    link: &'a SessionLink,
    id: u64,
    stage: Stage,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Not queued: the server never saw it.
    Unsent,
    /// Queued, its answer not ended.
    Sent,
    /// Its answer ended.
    Answered,
}

impl<'a> Unanswered<'a> {
    /// Hold request `id` of `link`, not sent yet.
    pub(crate) fn new(link: &'a SessionLink, id: u64) -> Self {
        Self {
            link,
            id,
            stage: Stage::Unsent,
        }
    }

    /// Send `op` as the request.
    pub(crate) async fn send(&mut self, op: client_frame::Op) -> Result<(), ClientError> {
        self.link.send(self.id, op).await?;
        self.stage = Stage::Sent;
        Ok(())
    }

    /// Its answer ended: nothing is left to cancel.
    pub(crate) fn answered(&mut self) {
        self.stage = Stage::Answered;
    }
}

impl Drop for Unanswered<'_> {
    fn drop(&mut self) {
        self.link.forget(self.id);
        if self.stage == Stage::Sent {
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
