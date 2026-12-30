//! gRPC network implementation for openraft inter-node communication.
//!
//! Implements all 5 openraft network traits over tonic gRPC.
//! Uses opaque bytes (msgpack serialization) for all openraft types.
//!
//! A peer is dialed expecting the node identity its membership entry
//! records: the address there is only where to find it. A member that
//! records no identity is never dialed.

use core::pin::Pin;
use core::task::{Context, Poll};
use std::future::Future;
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use openraft::error::{RPCError, Unreachable};
use openraft::network::{
    Backoff, NetBackoff, NetSnapshot, NetStreamAppend, NetTransferLeader, NetVote, RPCOption,
};
use openraft::raft::AppendResult;
use openraft::raft::TransferLeaderError;
use openraft::{OptionalSend, RaftNetworkFactory};

use std::sync::Arc;

use coordinode_core::version::Handshake;

use coordinode_wire::peer::PeerTarget;

use coordinode_wire::peer::PeerConnections;

use super::admission::{
    DeploymentView, member_target, write_deployment, write_exchange_deployment,
};
use super::append_reply::AppendReply;
use super::version::{VersionGate, read_handshake, write_handshake};
use crate::member::MemberNode;
use crate::proto::internode::HandshakeRecord;
use crate::proto::internode::version_handshake_client::VersionHandshakeClient;
use crate::proto::replication::RaftPayload;
use crate::proto::replication::raft_service_client::RaftServiceClient;
use crate::storage::TypeConfig;

type C = TypeConfig;

// ── Serialization helpers ──────────────────────────────────────────

fn serialize<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, RPCError<C>> {
    rmp_serde::to_vec(value).map_err(|e| {
        RPCError::Unreachable(Unreachable::new(&std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("msgpack serialize error: {e}"),
        )))
    })
}

fn deserialize<T: serde::de::DeserializeOwned>(data: &[u8]) -> Result<T, RPCError<C>> {
    rmp_serde::from_slice(data).map_err(|e| {
        RPCError::Unreachable(Unreachable::new(&std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("msgpack deserialize error: {e}"),
        )))
    })
}

/// What `answer` carries, if it is of `group`, which was asked. A peer hosts
/// replicas of several groups, and what one of them answers says nothing of
/// another: not its vote, its position in the log or its members.
pub(super) fn of_group(group: u64, answer: RaftPayload) -> std::io::Result<Vec<u8>> {
    if answer.group != group {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("group {group} was answered for group {}", answer.group),
        ));
    }
    Ok(answer.data)
}

/// The consensus message `answer` of `group` carries.
fn read_answer<T: serde::de::DeserializeOwned>(
    group: u64,
    answer: RaftPayload,
) -> Result<T, RPCError<C>> {
    let data = of_group(group, answer).map_err(|e| RPCError::Unreachable(Unreachable::new(&e)))?;
    deserialize(&data)
}

fn tonic_to_rpc_error(status: tonic::Status) -> RPCError<C> {
    RPCError::Unreachable(Unreachable::new(&std::io::Error::new(
        std::io::ErrorKind::ConnectionAborted,
        format!("gRPC error: {status}"),
    )))
}

// ── Version records ────────────────────────────────────────────────

/// A call carrying this member's version record, its catalog layout and its
/// deployment.
fn stamped<T>(gate: &VersionGate, deployment: &DeploymentView, body: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(body);
    write_handshake(request.metadata_mut(), &gate.local_handshake());
    if let Some(deployment) = deployment.get() {
        write_deployment(request.metadata_mut(), deployment);
    }
    request
}

/// Learn the peer's version record from an answer's metadata.
fn learn(gate: &VersionGate, metadata: &tonic::metadata::MetadataMap) {
    if let Ok(peer) = read_handshake(metadata) {
        gate.observe(&peer);
    }
}

/// [`tonic_to_rpc_error`], learning the peer's record from a refusal first.
fn refused(gate: &VersionGate, status: tonic::Status) -> RPCError<C> {
    learn(gate, status.metadata());
    tonic_to_rpc_error(status)
}

// ── Shutdown ───────────────────────────────────────────────────────

/// Whether this node is shutting down. openraft's replication tasks can
/// outlive its core, each inside a call to a peer and holding a reader of the
/// log; a call to a peer that never answers would keep one there until the
/// call times out, and the node's shutdown waits for it. Once this is set,
/// every call in flight or made after fails at once.
#[derive(Clone)]
pub(crate) struct Closing(tokio::sync::watch::Receiver<bool>);

impl Closing {
    pub(crate) fn new(rx: tokio::sync::watch::Receiver<bool>) -> Self {
        Self(rx)
    }

    /// Resolves once the node shuts down, or once the node is gone.
    pub(crate) async fn closed(mut self) {
        // An error means the sender, and with it the node, is gone.
        let _ = self.0.wait_for(|closing| *closing).await;
    }

    fn is_closed(&self) -> bool {
        *self.0.borrow()
    }
}

pub(crate) fn shutting_down() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Interrupted,
        "this node is shutting down",
    )
}

/// `rpc`, unless the node starts shutting down first.
async fn unless_closing<T>(
    closing: &Closing,
    rpc: impl Future<Output = Result<T, RPCError<C>>>,
) -> Result<T, RPCError<C>> {
    tokio::select! {
        result = rpc => result,
        () = closing.clone().closed() => {
            Err(RPCError::Unreachable(Unreachable::new(&shutting_down())))
        }
    }
}

// ── Request sources ────────────────────────────────────────────────

/// What a streaming call reads its requests from, lent to the transport.
///
/// A call given up is not dropped by the transport at once: tonic queues it
/// behind the connection being dialed and looks at it again only when the
/// dial ends, up to the connect timeout later. The source, a reader of the
/// log or of a pinned store, would hold the engine all that time, so it goes
/// with the call: once the [`Lender`] drops, the transport is left with an
/// empty one.
///
/// To the transport the requests then end. That is no message to the peer: a
/// call given up is reset, append entries stand each on their own, and a
/// snapshot cut short is refused for its size.
struct Lent<S>(Arc<parking_lot::Mutex<Option<S>>>);

/// The caller's end of a [`Lent`] source, which takes it back when dropped.
struct Lender<S>(Arc<parking_lot::Mutex<Option<S>>>);

/// Lend `source` for as long as the returned lender lives. Requests are
/// encoded outside of it: taking it back waits for one item to be read, never
/// for a large one to be encoded.
fn lend<S>(source: S) -> (Lender<S>, Lent<S>) {
    // no-std: spin::Mutex; taken once per request sent, contended only by
    // the end of the call.
    let shared = Arc::new(parking_lot::Mutex::new(Some(source)));
    (Lender(Arc::clone(&shared)), Lent(shared))
}

impl<S: futures_util::Stream + Unpin> futures_util::Stream for Lent<S> {
    type Item = S::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        match self.0.lock().as_mut() {
            Some(source) => source.poll_next_unpin(cx),
            None => Poll::Ready(None),
        }
    }
}

impl<S> Drop for Lender<S> {
    fn drop(&mut self) {
        // Dropped with the lock released: it may let go of the engine.
        let taken = self.0.lock().take();
        drop(taken);
    }
}

// ── Member book ────────────────────────────────────────────────────

/// Where each member is found and whom it must prove there, as the
/// membership in effect says. A replication stream outlives a change to its
/// member's entry, so a call reads the entry here each time it dials rather
/// than keeping the one its stream started with: a member re-addressed is
/// reached at its new address with no other change.
#[derive(Default)]
pub(crate) struct MemberBook {
    // no-std: spin::RwLock; read when a peer client is built, written when
    // the membership changes.
    members: parking_lot::RwLock<std::collections::BTreeMap<u64, MemberNode>>,
}

impl MemberBook {
    /// Replace the book with the members of the membership in effect.
    pub(crate) fn set<'a>(&self, members: impl Iterator<Item = (&'a u64, &'a MemberNode)>) {
        *self.members.write() = members.map(|(&id, node)| (id, node.clone())).collect();
    }

    fn get(&self, node_id: u64) -> Option<MemberNode> {
        self.members.read().get(&node_id).cloned()
    }
}

/// Test builds only: the peer whose next snapshot a test waits for, and where
/// it is told whether there was anything to send.
#[cfg(feature = "test-faults")]
#[derive(Clone, Default)]
pub(crate) struct SnapshotTry(Arc<parking_lot::Mutex<Option<AwaitedTry>>>);

/// The peer awaited, and where its test is told.
#[cfg(feature = "test-faults")]
type AwaitedTry = (u64, tokio::sync::oneshot::Sender<bool>);

#[cfg(feature = "test-faults")]
impl SnapshotTry {
    /// Fires at the next snapshot openraft hands over for `peer`: `true` when
    /// it carries the store.
    pub(crate) fn to(&self, peer: u64) -> tokio::sync::oneshot::Receiver<bool> {
        let (tried, told) = tokio::sync::oneshot::channel();
        *self.0.lock() = Some((peer, tried));
        told
    }

    fn tried(&self, peer: u64, with_the_store: bool) {
        let waiting = self.0.lock().take_if(|(awaited, _)| *awaited == peer);
        if let Some((_, tried)) = waiting
            && tried.send(with_the_store).is_err()
        {
            tracing::debug!(peer, "nobody waits for the snapshot any more");
        }
    }
}

// ── Network Factory ────────────────────────────────────────────────

/// gRPC-based network factory for multi-node cluster.
pub struct GrpcNetworkFactory {
    /// This node's id — paired with the per-client target id so the test-only
    /// [`nemesis`](super::nemesis) partition matrix can gate directed RPCs.
    pub(crate) local_node_id: u64,
    /// Fails every peer call once this node shuts down.
    pub(crate) closing: Closing,
    /// This member's version view: stamps every call, learns from every
    /// answer.
    pub(crate) gate: Arc<VersionGate>,
    /// The deployment every call names.
    pub(crate) deployment: DeploymentView,
    /// The connections to peers, made under this member's security context.
    pub(crate) connections: Arc<PeerConnections>,
    /// The members as the membership in effect records them.
    pub(crate) book: Arc<MemberBook>,
    /// Test builds only: tells a test of a snapshot handed over to send.
    #[cfg(feature = "test-faults")]
    pub(crate) snapshot_try: SnapshotTry,
}

impl RaftNetworkFactory<C> for GrpcNetworkFactory {
    type Network = GrpcNetwork;

    async fn new_client(&mut self, target: u64, node: &MemberNode) -> Self::Network {
        GrpcNetwork {
            group: self.gate.group().raw(),
            local_node_id: self.local_node_id,
            target_node_id: target,
            first_seen: node.clone(),
            book: Arc::clone(&self.book),
            client: None,
            closing: self.closing.clone(),
            gate: Arc::clone(&self.gate),
            deployment: self.deployment.clone(),
            connections: Arc::clone(&self.connections),
            #[cfg(feature = "test-faults")]
            snapshot_try: self.snapshot_try.clone(),
        }
    }
}

/// Stub network factory for single-node testing without gRPC.
pub struct StubNetworkFactory;

impl RaftNetworkFactory<C> for StubNetworkFactory {
    type Network = StubNetwork;

    async fn new_client(
        &mut self,
        _target: u64,
        _node: &crate::member::MemberNode,
    ) -> Self::Network {
        StubNetwork
    }
}

// ── gRPC Network ───────────────────────────────────────────────────

/// gRPC connection to a single Raft peer. Lazily connects on first use.
pub struct GrpcNetwork {
    /// The consensus group every message to the peer names, so a server
    /// hosting several groups dispatches it to its replica of this one.
    group: u64,
    /// Source node id (this node), for the test-only partition nemesis gate.
    local_node_id: u64,
    /// Target peer node id, for the test-only partition nemesis gate.
    target_node_id: u64,
    /// The peer's entry when its stream started, until the book has one.
    first_seen: MemberNode,
    /// The members as the membership in effect records them.
    book: Arc<MemberBook>,
    /// The consensus client, and the peer it dials.
    client: Option<(PeerTarget, RaftServiceClient<tonic::transport::Channel>)>,
    /// Fails this peer's calls once this node shuts down.
    closing: Closing,
    gate: Arc<VersionGate>,
    /// The deployment calls name.
    deployment: DeploymentView,
    /// The connections calls travel over.
    connections: Arc<PeerConnections>,
    #[cfg(feature = "test-faults")]
    snapshot_try: SnapshotTry,
}

impl GrpcNetwork {
    /// Test-only network-partition gate. Returns an `Unreachable` RPC error when
    /// the [`nemesis`](super::nemesis) matrix has the directed link
    /// `local → target` blocked; a no-op (single relaxed atomic load) otherwise.
    fn partitioned(&self) -> Option<RPCError<C>> {
        if super::nemesis::is_blocked(self.local_node_id, self.target_node_id) {
            Some(RPCError::Unreachable(Unreachable::new(
                &std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    format!(
                        "nemesis: partitioned {} -> {}",
                        self.local_node_id, self.target_node_id
                    ),
                ),
            )))
        } else {
            None
        }
    }
}

impl GrpcNetwork {
    /// Get or create the gRPC client for this peer, over the server's shared
    /// connection to it. The connection reconnects on its own after a drop;
    /// with openraft's `NetBackoff` (200ms infinite retry) this recovers from
    /// network partitions and peer restarts.
    async fn get_client(
        &mut self,
    ) -> Result<&mut RaftServiceClient<tonic::transport::Channel>, RPCError<C>> {
        self.ensure_peer_matches().await?;
        let peer = self.peer()?;
        // A client made for where the peer was before it moved is replaced.
        if self
            .client
            .as_ref()
            .is_none_or(|(dialed, _)| *dialed != peer)
        {
            let channel = self.channel(&peer)?;
            self.client = Some((peer, RaftServiceClient::new(channel)));
        }

        // Safe: we just set client above if it was None
        self.client
            .as_mut()
            .map(|(_, client)| client)
            .ok_or_else(|| {
                RPCError::Unreachable(Unreachable::new(&std::io::Error::other(
                    "client initialization failed",
                )))
            })
    }

    /// A peer last seen at another pair is sent the version exchange alone:
    /// nothing of the consensus goes to it until it reports this member's
    /// pair.
    async fn ensure_peer_matches(&mut self) -> Result<(), RPCError<C>> {
        if self.gate.peer_matches(self.target_node_id) != Some(false) {
            return Ok(());
        }
        let channel = self.channel(&self.peer()?)?;
        let mut exchange = VersionHandshakeClient::new(channel);
        let record = self.gate.local_handshake();
        let mut request = tonic::Request::new(HandshakeRecord {
            record: record.encode(),
        });
        write_handshake(request.metadata_mut(), &record);
        if let Some(deployment) = self.deployment.get() {
            write_exchange_deployment(request.metadata_mut(), deployment);
        }
        let answer = exchange
            .exchange(request)
            .await
            .map_err(tonic_to_rpc_error)?;
        if let Ok(peer) = Handshake::decode(&answer.into_inner().record) {
            self.gate.observe(&peer);
        }
        if self.gate.peer_matches(self.target_node_id) == Some(true) {
            return Ok(());
        }
        Err(RPCError::Unreachable(Unreachable::new(
            &std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "node {} runs another version than {}",
                    self.target_node_id,
                    self.gate.pair()
                ),
            ),
        )))
    }

    /// The peer as the membership in effect records it: where to find it
    /// and the identity it must prove there.
    fn peer(&self) -> Result<PeerTarget, RPCError<C>> {
        let node = self
            .book
            .get(self.target_node_id)
            .unwrap_or_else(|| self.first_seen.clone());
        member_target(&node).ok_or_else(|| {
            unreachable(format!(
                "node {} at '{}' records no node identity to expect",
                self.target_node_id, node.addr
            ))
        })
    }

    /// A handle onto the one connection to `peer`, made expecting its
    /// identity.
    fn channel(&self, peer: &PeerTarget) -> Result<tonic::transport::Channel, RPCError<C>> {
        self.connections
            .channel(peer)
            .map_err(|e| unreachable(e.to_string()))
    }

    /// Where the peer is found, for messages.
    fn addr(&self) -> String {
        self.book
            .get(self.target_node_id)
            .unwrap_or_else(|| self.first_seen.clone())
            .addr
    }
}

fn unreachable(reason: String) -> RPCError<C> {
    RPCError::Unreachable(Unreachable::new(&std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        reason,
    )))
}

impl NetBackoff<C> for GrpcNetwork {
    fn backoff(&self) -> Option<Backoff> {
        // Infinite 200ms backoff (matches openraft default).
        // openraft enables backoff after 20 consecutive errors.
        Some(Backoff::new(std::iter::repeat(Duration::from_millis(200))))
    }
}

impl NetVote<C> for GrpcNetwork {
    async fn vote(
        &mut self,
        rpc: openraft::raft::VoteRequest<C>,
        _option: RPCOption,
    ) -> Result<openraft::raft::VoteResponse<C>, RPCError<C>> {
        if let Some(e) = self.partitioned() {
            return Err(e);
        }
        let closing = self.closing.clone();
        let gate = Arc::clone(&self.gate);
        let deployment = self.deployment.clone();
        unless_closing(&closing, async {
            let request = stamped(
                &gate,
                &deployment,
                RaftPayload {
                    data: serialize(&rpc)?,
                    group: self.group,
                },
            );
            let client = self.get_client().await?;
            let response = client.vote(request).await.map_err(|s| refused(&gate, s))?;
            learn(&gate, response.metadata());
            read_answer(self.group, response.into_inner())
        })
        .await
    }

    /// Asked of the peer itself: the engine's default answers "granted"
    /// without asking anyone, and a member cut off from its leader would then
    /// raise its term and depose a healthy leader on its return. A peer that
    /// cannot be reached is an error, never a grant.
    async fn pre_vote(
        &mut self,
        rpc: openraft::raft::VoteRequest<C>,
        _option: RPCOption,
    ) -> Result<openraft::raft::VoteResponse<C>, RPCError<C>> {
        if let Some(e) = self.partitioned() {
            return Err(e);
        }
        let closing = self.closing.clone();
        let gate = Arc::clone(&self.gate);
        let deployment = self.deployment.clone();
        unless_closing(&closing, async {
            let request = stamped(
                &gate,
                &deployment,
                RaftPayload {
                    data: serialize(&rpc)?,
                    group: self.group,
                },
            );
            let client = self.get_client().await?;
            let response = client
                .pre_vote(request)
                .await
                .map_err(|s| refused(&gate, s))?;
            learn(&gate, response.metadata());
            read_answer(self.group, response.into_inner())
        })
        .await
    }
}

impl NetStreamAppend<C> for GrpcNetwork {
    fn stream_append<'s, S>(
        &'s mut self,
        input: S,
        _option: RPCOption,
    ) -> futures_util::future::BoxFuture<
        's,
        Result<BoxStream<'s, Result<AppendResult<C>, RPCError<C>>>, RPCError<C>>,
    >
    where
        S: futures_util::Stream<Item = openraft::raft::AppendEntriesRequest<C>>
            + OptionalSend
            + Unpin
            + 'static,
    {
        let partition = self.partitioned();
        let (local, target) = (self.local_node_id, self.target_node_id);
        let group = self.group;
        let closing = self.closing.clone();
        let gate = Arc::clone(&self.gate);
        let deployment = self.deployment.clone();
        Box::pin(async move {
            // The first request before anything else: openraft sleeps out the
            // replication backoff inside the request stream, so a stream that
            // failed to open before taking a request would retry with no
            // backoff at all, about once a millisecond while the peer is down.
            let mut input = input;
            let Some(first) = input.next().await else {
                return Ok(Box::pin(futures_util::stream::empty()) as BoxStream<'s, _>);
            };
            let input = futures_util::stream::once(std::future::ready(first)).chain(input);
            if let Some(e) = partition {
                return Err(e);
            }
            let client = unless_closing(&closing, self.get_client()).await?;
            let (lender, input) = lend(input);

            // Map openraft AppendEntriesRequest stream → msgpack bytes → RaftPayload stream.
            // A partition cuts a stream that is already open too: the request
            // side ends at the first entry sent across a blocked link.
            let request_stream = input
                .take_while(move |_| {
                    futures_util::future::ready(!super::nemesis::is_blocked(local, target))
                })
                .map(move |req| {
                    #[cfg(feature = "stage-timing")]
                    if let (Some(first), Some(last)) = (req.entries.first(), req.entries.last()) {
                        coordinode_storage::stage_timing::trace::range(
                            first.log_id.index,
                            last.log_id.index,
                            "sent",
                            target,
                        );
                    }
                    let data = rmp_serde::to_vec(&req).unwrap_or_default();
                    RaftPayload { data, group }
                });

            // Call bidi streaming RPC
            let response = unless_closing(&closing, async {
                client
                    .stream_append(stamped(&gate, &deployment, request_stream))
                    .await
                    .map_err(|s| refused(&gate, s))
            })
            .await?;
            learn(&gate, response.metadata());

            // Map response stream: RaftPayload → AppendReply → AppendResult.
            // A reply across a blocked link is lost, as it would be on the wire.
            let output = response.into_inner().map(move |result| {
                // The requests are lent for as long as the replies are read.
                let _lent = &lender;
                if super::nemesis::is_blocked(target, local) {
                    return Err(RPCError::Unreachable(Unreachable::new(
                        &std::io::Error::new(
                            std::io::ErrorKind::NotConnected,
                            format!("nemesis: partitioned {target} -> {local}"),
                        ),
                    )));
                }
                let payload = result.map_err(tonic_to_rpc_error)?;
                let reply: AppendReply = read_answer(group, payload)?;
                #[cfg(feature = "stage-timing")]
                if let AppendReply::Accepted(Some(accepted)) = &reply {
                    coordinode_storage::stage_timing::trace::answered_through(
                        accepted.index,
                        target,
                    );
                }
                Ok(AppendResult::from(reply))
            });

            // A shutdown cuts the replies short with an error, not a clean
            // end: a clean end would leave the entries sent awaiting replies.
            let cut = closing.clone();
            let output = output.take_until(closing.closed()).chain(
                futures_util::stream::once(async move { cut.is_closed() }).filter_map(
                    |closed| async move {
                        closed
                            .then(|| Err(RPCError::Unreachable(Unreachable::new(&shutting_down()))))
                    },
                ),
            );

            Ok(Box::pin(output) as BoxStream<'s, _>)
        })
    }
}

impl NetSnapshot<C> for GrpcNetwork {
    type SnapshotData = crate::snapshot::SnapshotData;

    async fn full_snapshot(
        &mut self,
        vote: openraft::type_config::alias::VoteOf<C>,
        snapshot: openraft::type_config::alias::SnapshotOf<C, Self::SnapshotData>,
        cancel: impl Future<Output = openraft::error::ReplicationClosed> + OptionalSend + 'static,
        option: RPCOption,
    ) -> Result<openraft::raft::SnapshotResponse<C>, openraft::error::StreamingError<C>> {
        if super::nemesis::is_blocked(self.local_node_id, self.target_node_id) {
            return Err(openraft::error::StreamingError::Unreachable(
                Unreachable::new(&std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    format!(
                        "nemesis: partitioned {} -> {}",
                        self.local_node_id, self.target_node_id
                    ),
                )),
            ));
        }
        let target_addr = self.addr();
        let closing = self.closing.clone();
        // Everything that waits on the peer, its version record included, ends
        // when replication is cancelled (leader steps down, follower removed)
        // and when the node shuts down. The snapshot goes with it.
        tokio::select! {
            sent = self.send_snapshot(vote, snapshot, &target_addr, option.soft_ttl()) => sent,
            closed = cancel => {
                tracing::warn!(
                    target = %target_addr,
                    "snapshot transfer cancelled by openraft"
                );
                Err(openraft::error::StreamingError::Closed(closed))
            }
            () = closing.closed() => Err(openraft::error::StreamingError::Unreachable(
                Unreachable::new(&shutting_down()),
            )),
        }
    }
}

impl GrpcNetwork {
    /// Send `snapshot` and wait for the peer to install it. The peer must
    /// admit the transfer within `opening`; how long it then takes is its
    /// disk's to say, and only a lost connection, a cancellation or a
    /// shutdown ends the wait. Dropping the future lets the pinned store go,
    /// wherever the call stands.
    async fn send_snapshot(
        &mut self,
        vote: openraft::type_config::alias::VoteOf<C>,
        snapshot: openraft::type_config::alias::SnapshotOf<C, crate::snapshot::SnapshotData>,
        target_addr: &str,
        opening: Duration,
    ) -> Result<openraft::raft::SnapshotResponse<C>, openraft::error::StreamingError<C>> {
        let gate = Arc::clone(&self.gate);
        let deployment = self.deployment.clone();
        let group = self.group;
        let open_by = tokio::time::Instant::now() + opening;
        let io_unreachable = |e: std::io::Error| {
            #[cfg(test)]
            super::transfer_log::FAILED.lock().push(e.to_string());
            openraft::error::StreamingError::Unreachable(Unreachable::new(&e))
        };
        let not_opened = |_| {
            io_unreachable(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("the peer did not admit the snapshot within {opening:?}"),
            ))
        };
        #[cfg(feature = "test-faults")]
        self.snapshot_try.tried(
            self.target_node_id,
            matches!(
                snapshot.snapshot,
                crate::snapshot::SnapshotData::Pinned { .. }
            ),
        );
        // Before the peer is reached: with nothing to send there is no
        // transfer to open. openraft backs off and asks for a snapshot anew.
        let (mut transfer, work) = match snapshot.snapshot {
            crate::snapshot::SnapshotData::Pinned { transfer, _work } => (transfer, _work),
            crate::snapshot::SnapshotData::Withheld { reason } => {
                return Err(io_unreachable(std::io::Error::other(format!(
                    "this member cannot send a snapshot yet: {reason}"
                ))));
            }
            crate::snapshot::SnapshotData::Empty | crate::snapshot::SnapshotData::Received(_) => {
                return Err(io_unreachable(std::io::Error::other(
                    "only a pinned store can be sent as a snapshot",
                )));
            }
        };
        let client = tokio::time::timeout_at(open_by, self.get_client())
            .await
            .map_err(not_opened)?
            .map_err(|e| {
                io_unreachable(std::io::Error::new(
                    std::io::ErrorKind::ConnectionAborted,
                    e.to_string(),
                ))
            })?;

        // A header message, then the pinned store in chunks read off the
        // runtime as the stream is consumed: the snapshot is never in memory
        // whole, and never copied on this side.
        let data_size = transfer.len();
        // Two chunks ahead at most: the reader waits on the send.
        let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(2);
        tokio::task::spawn_blocking(move || {
            use std::io::Read;
            // Released once the stream ends or the send is dropped.
            let _work = work;
            let mut left = data_size;
            while left > 0 {
                // At most SNAPSHOT_CHUNK_SIZE, a usize.
                let len = left.min(crate::snapshot::SNAPSHOT_CHUNK_SIZE as u64) as usize;
                let mut chunk = vec![0u8; len];
                if let Err(e) = transfer.read_exact(&mut chunk) {
                    tracing::warn!(%e, "reading the pinned store to send it");
                    return;
                }
                if chunk_tx.blocking_send(chunk).is_err() {
                    return;
                }
                left -= len as u64;
            }
        });

        let header = crate::snapshot::SnapshotTransferHeader {
            vote,
            meta: snapshot.meta.clone(),
            data_size,
        };

        let header_msg = crate::snapshot::SnapshotChunkMessage::Header(header);
        let invalid = |what: String| {
            io_unreachable(std::io::Error::new(std::io::ErrorKind::InvalidData, what))
        };
        let header_bytes = rmp_serde::to_vec(&header_msg)
            .map_err(|e| invalid(format!("serialize snapshot header: {e}")))?;

        tracing::info!(
            data_bytes = data_size,
            chunks = data_size.div_ceil(crate::snapshot::SNAPSHOT_CHUNK_SIZE as u64),
            target = %target_addr,
            "sending chunked snapshot to follower"
        );

        // A read failure ends the stream early and a chunk that fails to
        // encode is left out: the receiver then refuses the transfer for its
        // short size and the RPC fails. Taken back when the call ends, however
        // it does: the reader of the pinned store then finds nobody to send
        // to and lets it go.
        let (_lender, chunks) = lend(futures_util::stream::poll_fn(move |cx| {
            chunk_rx.poll_recv(cx)
        }));
        let chunks = chunks.filter_map(move |chunk| async move {
            let message = crate::snapshot::SnapshotChunkMessage::DataChunk(chunk);
            match rmp_serde::to_vec(&message) {
                Ok(data) => Some(RaftPayload { data, group }),
                Err(e) => {
                    tracing::warn!(%e, "encoding a snapshot chunk");
                    None
                }
            }
        });
        let request_stream = futures_util::stream::once(async move {
            RaftPayload {
                data: header_bytes,
                group,
            }
        })
        .chain(chunks);

        let failed = |status: tonic::Status| {
            learn(&gate, status.metadata());
            io_unreachable(std::io::Error::new(
                std::io::ErrorKind::ConnectionAborted,
                format!("snapshot gRPC error: {status}"),
            ))
        };
        let call = client.snapshot(stamped(&gate, &deployment, request_stream));
        let response = tokio::time::timeout_at(open_by, call)
            .await
            .map_err(not_opened)?
            .map_err(failed)?;

        learn(&gate, response.metadata());
        let answer = response
            .into_inner()
            .message()
            .await
            .map_err(failed)?
            .ok_or_else(|| {
                io_unreachable(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the peer ended the transfer without an answer",
                ))
            })?;
        let answer = of_group(group, answer).map_err(io_unreachable)?;
        let snap_response: openraft::raft::SnapshotResponse<C> = rmp_serde::from_slice(&answer)
            .map_err(|e| invalid(format!("deserialize snapshot response: {e}")))?;

        tracing::info!("snapshot transfer to {} complete", target_addr);
        Ok(snap_response)
    }
}

impl NetTransferLeader<C> for GrpcNetwork {
    async fn transfer_leader(
        &mut self,
        req: openraft::raft::TransferLeaderRequest<C>,
        _option: RPCOption,
    ) -> Result<Result<(), TransferLeaderError<C>>, RPCError<C>> {
        if let Some(e) = self.partitioned() {
            return Err(e);
        }
        let closing = self.closing.clone();
        let gate = Arc::clone(&self.gate);
        let deployment = self.deployment.clone();
        unless_closing(&closing, async {
            let request = stamped(
                &gate,
                &deployment,
                RaftPayload {
                    data: serialize(&req)?,
                    group: self.group,
                },
            );
            let client = self.get_client().await?;
            // The server maps any application-level transfer error to a gRPC
            // Status (→ outer RPCError below); a successful RPC means the
            // remote accepted the transfer, so the inner result is Ok.
            let response = client
                .transfer_leader(request)
                .await
                .map_err(|s| refused(&gate, s))?;
            learn(&gate, response.metadata());
            Ok(Ok(()))
        })
        .await
    }
}

// ── Stub Network ───────────────────────────────────────────────────

/// Stub for single-node — returns Unreachable for all RPCs.
pub struct StubNetwork;

impl NetBackoff<C> for StubNetwork {
    fn backoff(&self) -> Option<Backoff> {
        Some(Backoff::new(std::iter::repeat(Duration::from_millis(200))))
    }
}

impl NetVote<C> for StubNetwork {
    async fn vote(
        &mut self,
        _rpc: openraft::raft::VoteRequest<C>,
        _option: RPCOption,
    ) -> Result<openraft::raft::VoteResponse<C>, RPCError<C>> {
        Err(RPCError::Unreachable(Unreachable::new(
            &std::io::Error::new(std::io::ErrorKind::NotConnected, "stub: no peers"),
        )))
    }

    async fn pre_vote(
        &mut self,
        _rpc: openraft::raft::VoteRequest<C>,
        _option: RPCOption,
    ) -> Result<openraft::raft::VoteResponse<C>, RPCError<C>> {
        Err(RPCError::Unreachable(Unreachable::new(
            &std::io::Error::new(std::io::ErrorKind::NotConnected, "stub: no peers"),
        )))
    }
}

impl NetStreamAppend<C> for StubNetwork {
    fn stream_append<'s, S>(
        &'s mut self,
        _input: S,
        _option: RPCOption,
    ) -> futures_util::future::BoxFuture<
        's,
        Result<BoxStream<'s, Result<AppendResult<C>, RPCError<C>>>, RPCError<C>>,
    >
    where
        S: futures_util::Stream<Item = openraft::raft::AppendEntriesRequest<C>>
            + OptionalSend
            + Unpin
            + 'static,
    {
        Box::pin(async {
            Err(RPCError::Unreachable(Unreachable::new(
                &std::io::Error::new(std::io::ErrorKind::NotConnected, "stub: no peers"),
            )))
        })
    }
}

impl NetSnapshot<C> for StubNetwork {
    type SnapshotData = crate::snapshot::SnapshotData;

    async fn full_snapshot(
        &mut self,
        _vote: openraft::type_config::alias::VoteOf<C>,
        _snapshot: openraft::type_config::alias::SnapshotOf<C, Self::SnapshotData>,
        _cancel: impl Future<Output = openraft::error::ReplicationClosed> + OptionalSend + 'static,
        _option: RPCOption,
    ) -> Result<openraft::raft::SnapshotResponse<C>, openraft::error::StreamingError<C>> {
        Err(openraft::error::StreamingError::Unreachable(
            Unreachable::new(&std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "stub: no peers",
            )),
        ))
    }
}

impl NetTransferLeader<C> for StubNetwork {
    async fn transfer_leader(
        &mut self,
        _req: openraft::raft::TransferLeaderRequest<C>,
        _option: RPCOption,
    ) -> Result<Result<(), TransferLeaderError<C>>, RPCError<C>> {
        Err(RPCError::Unreachable(Unreachable::new(
            &std::io::Error::new(std::io::ErrorKind::NotConnected, "stub: no peers"),
        )))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
