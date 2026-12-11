//! Inter-node segment transfer: the gRPC transport for replication repair,
//! operator-commanded migration, and node resync.
//!
//! Carries swarm pieces between nodes via the `SegmentTransferService` RPC. The
//! source streams a header (segment id + transfer manifest) followed by one
//! frame per encoded piece; the target verifies each piece, decodes it, and
//! assembles the segment with a [`coordinode_swarm::SegmentWriter`]. The piece
//! model, checksums, encodings, and scheduling live in `coordinode-swarm`; this
//! module is the wire adapter that moves the bytes.
//!
//! The receive path ([`receive`]) is generic over the frame stream so it is
//! testable without a network; the tonic service ([`SegmentTransferHandler`]) is
//! a thin wrapper, and [`build_frames`] is the matching source side.

use std::sync::Arc;

use coordinode_storage::engine::scope::{NamespaceId, Scope, TreeId};
use coordinode_storage::placement::{KeyRange, partition_from_wire_tag};
use coordinode_swarm::{
    NodeId, PieceBitfield, PieceEncoding, PieceIndex, PieceSource, PieceStore, SegmentId,
    SegmentManifest, SegmentWriter, SourceCandidate, SwarmError, SwarmResult,
};
use coordinode_wire::peer::{PeerAdmission, PeerConnectInfo, PeerConnections, PeerTarget};
use futures_util::{Stream, StreamExt};
use tonic::transport::Channel;
use tonic::{Request, Response, Status, Streaming};

use proto::segment_transfer_service_client::SegmentTransferServiceClient;

use proto::piece_data::Frame;
use proto::{
    PieceData, PieceFrame, PieceRequest, SegmentDescriptorRef, SegmentManifestReply,
    SegmentManifestRequest, SegmentTransferHeader, TransferAck,
};

/// Generated gRPC stubs for `coordinode/v1/replication/transfer.proto`:
/// `segment_transfer_service_{server,client}`, `PieceData`,
/// `SegmentTransferHeader`, `PieceFrame`, `TransferAck`.
#[allow(clippy::all, clippy::pedantic, missing_docs)]
pub mod proto {
    tonic::include_proto!("coordinode.v1.replication");

    /// Encoded descriptor set of the segment transfer service.
    pub const DESCRIPTOR_SET: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/transfer.descriptor.bin"));
}

/// Where a fully received, checksum-verified segment is placed on the target.
/// The transport hands off the assembled raw bytes; the implementation decides
/// how they land in local storage (replace a corrupt segment, install a migrated
/// one, fill a resync gap).
pub trait SegmentSink: Send + Sync {
    /// Persist the assembled raw segment bytes under `segment`. May block;
    /// the transport calls it off the async runtime.
    ///
    /// # Errors
    /// Implementation-defined storage failure, surfaced to the source in the
    /// transfer ack.
    fn store_segment(&self, segment: SegmentId, data: &[u8]) -> Result<(), String>;
}

/// A built segment ready to serve: its transfer manifest plus the wire (encoded)
/// pieces in index order.
pub struct BuiltSegment {
    /// Per-piece + whole-segment checksums, encoding, and sizes.
    pub manifest: SegmentManifest,
    /// Wire (encoded) bytes of each piece, in index order.
    pub wire: Vec<Vec<u8>>,
}

/// Source side of the receiver-driven swarm pull: builds a segment's pieces from
/// local storage on demand so peers can fetch the manifest and individual pieces
/// by index. Deterministic — the same `(partition, range, piece_size, encoding)`
/// yields byte-identical pieces on every node, so a piece pulled from one peer
/// interleaves with pieces from another.
pub trait SegmentSource: Send + Sync {
    /// Build (or, unless `fresh`, return a cached) [`BuiltSegment`] for the
    /// segment in `partition` covering `range`, split into `piece_size`-byte
    /// pieces under `encoding`. A manifest request builds fresh, so a pull
    /// gets the store as it stands; the piece requests that follow read the
    /// build the manifest described. May block; the transport calls it off
    /// the async runtime.
    ///
    /// # Errors
    /// A storage / split failure, surfaced to the requesting peer.
    fn build_segment(
        &self,
        subject: &SegmentSubject,
        piece_size: usize,
        encoding: PieceEncoding,
        fresh: bool,
    ) -> Result<Arc<BuiltSegment>, String>;
}

/// What a segment holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentSubject {
    /// The current rows of `tree` in the half-open `range`.
    Range {
        /// The tree the rows live in.
        tree: TreeId,
        /// The rows' key range; unbounded is the whole partition.
        range: KeyRange,
    },
    /// The retained history of one index generation of a namespace, for a
    /// local replacement copy of it.
    History {
        /// The namespace whose index the generation is of.
        namespace: NamespaceId,
        /// The generation, as its raw `GenerationId`.
        generation: u64,
    },
}

/// Build the wire frames for one segment transfer: a leading header carrying the
/// manifest, then one frame per wire piece in index order. The source side of a
/// transfer (the matching receive side is [`receive`]).
pub fn build_frames(
    segment: SegmentId,
    manifest: &SegmentManifest,
    wire_pieces: &[Vec<u8>],
) -> Vec<PieceData> {
    let (encoding, zstd_level) = manifest.encoding.to_wire();
    let mut frames = Vec::with_capacity(wire_pieces.len() + 1);
    frames.push(PieceData {
        frame: Some(Frame::Header(SegmentTransferHeader {
            segment_id: segment.0,
            encoding,
            zstd_level,
            piece_hashes: manifest.piece_hashes.clone(),
            total_hash: manifest.total_hash,
            piece_size: manifest.piece_size as u32,
            total_len: manifest.total_len as u64,
        })),
    });
    for (index, wire) in wire_pieces.iter().enumerate() {
        frames.push(PieceData {
            frame: Some(Frame::Piece(PieceFrame {
                index: index as u32,
                wire: wire.clone(),
            })),
        });
    }
    frames
}

/// Gather every wire frame for `segment` from a [`PieceStore`] (the source's
/// manifest plus each wire piece in order), ready to stream to a peer. The
/// network layer wraps these in the client RPC; keeping the gather here (rather
/// than in the connection layer) lets it be tested against [`receive`] without a
/// transport.
///
/// # Errors
/// Any [`PieceStore`] error (unknown segment, unreadable piece).
pub fn frames_for(store: &dyn PieceStore, segment: SegmentId) -> SwarmResult<Vec<PieceData>> {
    let manifest = store.manifest(segment)?;
    let mut wire = Vec::with_capacity(manifest.piece_count() as usize);
    for index in 0..manifest.piece_count() {
        wire.push(store.wire_piece(segment, index)?);
    }
    Ok(build_frames(segment, &manifest, &wire))
}

/// Receive one segment from a frame stream: read the header, assemble the pieces
/// through a [`SegmentWriter`] (verify + decode each), and hand the result to
/// `sink` on a blocking thread. A checksum / decode / storage failure yields an
/// ack with `ok = false` (corrupt data is never stored); a malformed stream (no
/// header, stray header) is a protocol error ([`Status`]).
///
/// # Errors
/// [`Status`] for a transport error or a malformed frame sequence.
pub async fn receive<St, S>(mut stream: St, sink: Arc<S>) -> Result<TransferAck, Status>
where
    St: Stream<Item = Result<PieceData, Status>> + Unpin,
    S: SegmentSink + ?Sized + 'static,
{
    let header = match stream.next().await.transpose()?.and_then(|pd| pd.frame) {
        Some(Frame::Header(h)) => h,
        Some(Frame::Piece(_)) => {
            return Err(Status::invalid_argument("first frame must be a header"));
        }
        None => return Err(Status::invalid_argument("empty transfer stream")),
    };

    let manifest = manifest_from_header(&header).map_err(Status::invalid_argument)?;
    let segment = SegmentId(header.segment_id);
    let mut writer = SegmentWriter::new(&manifest, Vec::with_capacity(manifest.total_len));
    let mut received = 0u32;

    while let Some(item) = stream.next().await {
        match item?.frame {
            Some(Frame::Piece(p)) => {
                if let Err(e) = writer.push(&p.wire) {
                    return Ok(fail(received, e.to_string()));
                }
                received += 1;
            }
            Some(Frame::Header(_)) => {
                return Err(Status::invalid_argument("unexpected second header"));
            }
            None => return Err(Status::invalid_argument("empty frame")),
        }
    }

    let data = match writer.finish() {
        Ok(d) => d,
        Err(e) => return Ok(fail(received, e.to_string())),
    };
    let stored = tokio::task::spawn_blocking(move || sink.store_segment(segment, &data))
        .await
        .map_err(|e| Status::internal(format!("store task: {e}")))?;
    match stored {
        Ok(()) => Ok(TransferAck {
            ok: true,
            error: String::new(),
            pieces_received: received,
        }),
        Err(e) => Ok(fail(received, e)),
    }
}

fn fail(received: u32, error: String) -> TransferAck {
    TransferAck {
        ok: false,
        error,
        pieces_received: received,
    }
}

fn manifest_from_header(h: &SegmentTransferHeader) -> Result<SegmentManifest, String> {
    let encoding = PieceEncoding::from_wire(h.encoding, h.zstd_level).map_err(|e| e.to_string())?;
    Ok(SegmentManifest {
        piece_size: h.piece_size as usize,
        total_len: h.total_len as usize,
        encoding,
        piece_hashes: h.piece_hashes.clone(),
        total_hash: h.total_hash,
    })
}

/// Maps a wire [`SegmentDescriptorRef`] to a built segment via a
/// [`SegmentSource`]: decodes the subject (a generation, else the partition
/// tag and key range) and split parameters, then builds (fresh when `fresh`,
/// else from the cache) the pieces on a blocking thread.
async fn build_from_ref<Src: SegmentSource + 'static>(
    source: Arc<Src>,
    seg: &SegmentDescriptorRef,
    fresh: bool,
) -> Result<Arc<BuiltSegment>, Status> {
    let subject = match seg.generation {
        // An index generation lives in a namespace's index tree.
        Some(generation) => match Scope::from_wire(seg.namespace) {
            Scope::Namespace(namespace) => SegmentSubject::History {
                namespace,
                generation,
            },
            Scope::System => {
                return Err(Status::invalid_argument(
                    "an index generation names no namespace",
                ));
            }
        },
        None => {
            let tag = u8::try_from(seg.partition).map_err(|_| {
                Status::invalid_argument(format!("partition tag {} out of range", seg.partition))
            })?;
            let partition = partition_from_wire_tag(tag)
                .ok_or_else(|| Status::invalid_argument(format!("unknown partition tag {tag}")))?;
            let tree = TreeId::from_wire(seg.namespace, partition).ok_or_else(|| {
                Status::invalid_argument(format!(
                    "set {} holds no {} tree",
                    seg.namespace,
                    partition.name()
                ))
            })?;
            SegmentSubject::Range {
                tree,
                range: KeyRange {
                    start: seg.range_start.clone(),
                    end: seg.range_end.clone(),
                },
            }
        }
    };
    let encoding = PieceEncoding::from_wire(seg.encoding, seg.zstd_level)
        .map_err(|e| Status::invalid_argument(e.to_string()))?;
    let piece_size = seg.piece_size as usize;
    tokio::task::spawn_blocking(move || source.build_segment(&subject, piece_size, encoding, fresh))
        .await
        .map_err(|e| Status::internal(format!("build task: {e}")))?
        .map_err(Status::internal)
}

/// How a member reaches its peers' segment services: the connections made
/// under its security context, and the admission that marks each call so
/// the peer admits it.
#[derive(Clone)]
pub struct PeerLinks {
    /// The member's connections to its peers.
    pub connections: Arc<PeerConnections>,
    /// The member's admission, stamping its outbound calls.
    pub admission: Arc<dyn PeerAdmission>,
}

impl std::fmt::Debug for PeerLinks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerLinks")
            .field("connections", &self.connections)
            .finish_non_exhaustive()
    }
}

impl PeerLinks {
    /// `message` as a call to a peer, marked so the peer admits it.
    pub(crate) fn request<T>(&self, message: T) -> Request<T> {
        let mut request = Request::new(message);
        self.admission.stamp(request.metadata_mut());
        request
    }
}

/// The target-side tonic service: assembles inbound transfers into the injected
/// store ([`SegmentSink`]) and serves the receiver-driven pull from it
/// ([`SegmentSource`]). Only a member of the group, connected under its node
/// identity, is served.
pub struct SegmentTransferHandler<S: SegmentSink + SegmentSource> {
    store: Arc<S>,
    admission: Arc<dyn PeerAdmission>,
}

impl<S: SegmentSink + SegmentSource> SegmentTransferHandler<S> {
    /// Build a handler over `store`, which both installs received segments and
    /// serves local ones to the peers `admission` admits.
    pub fn new(store: Arc<S>, admission: Arc<dyn PeerAdmission>) -> Self {
        Self { store, admission }
    }

    /// Admit the caller of `request`, or the refusal to answer it with.
    fn admit<T>(&self, request: &Request<T>) -> Result<(), Status> {
        self.admission
            .admit_peer(
                request.extensions().get::<PeerConnectInfo>(),
                request.metadata(),
            )
            .map(|_| ())
    }
}

#[tonic::async_trait]
impl<S: SegmentSink + SegmentSource + 'static>
    proto::segment_transfer_service_server::SegmentTransferService for SegmentTransferHandler<S>
{
    async fn transfer_pieces(
        &self,
        request: Request<Streaming<PieceData>>,
    ) -> Result<Response<TransferAck>, Status> {
        self.admit(&request)?;
        // Each piece is admitted again: a sender removed from the group or
        // cut off mid-stream gets the rest of its stream refused.
        let info = request.extensions().get::<PeerConnectInfo>().cloned();
        let metadata = request.metadata().clone();
        let admission = Arc::clone(&self.admission);
        let pieces = request.into_inner().map(move |item| {
            admission.admit_peer(info.as_ref(), &metadata)?;
            item
        });
        receive(pieces, Arc::clone(&self.store))
            .await
            .map(Response::new)
    }

    async fn get_segment_manifest(
        &self,
        request: Request<SegmentManifestRequest>,
    ) -> Result<Response<SegmentManifestReply>, Status> {
        self.admit(&request)?;
        let seg = request
            .into_inner()
            .segment
            .ok_or_else(|| Status::invalid_argument("missing segment descriptor"))?;
        let built = build_from_ref(Arc::clone(&self.store), &seg, true).await?;
        let (encoding, zstd_level) = built.manifest.encoding.to_wire();
        // A node serving from local storage built every piece, so it can serve
        // all of them: a full bitfield.
        let bitfield = PieceBitfield::full(built.manifest.piece_count()).to_le_bytes();
        Ok(Response::new(SegmentManifestReply {
            manifest: Some(SegmentTransferHeader {
                segment_id: seg.segment_id,
                encoding,
                zstd_level,
                piece_hashes: built.manifest.piece_hashes.clone(),
                total_hash: built.manifest.total_hash,
                piece_size: built.manifest.piece_size as u32,
                total_len: built.manifest.total_len as u64,
            }),
            piece_bitfield: bitfield,
        }))
    }

    async fn get_piece(
        &self,
        request: Request<PieceRequest>,
    ) -> Result<Response<PieceFrame>, Status> {
        self.admit(&request)?;
        let req = request.into_inner();
        let seg = req
            .segment
            .ok_or_else(|| Status::invalid_argument("missing segment descriptor"))?;
        let built = build_from_ref(Arc::clone(&self.store), &seg, false).await?;
        let wire = built
            .wire
            .get(req.index as usize)
            .ok_or_else(|| Status::out_of_range(format!("piece {} out of range", req.index)))?
            .clone();
        Ok(Response::new(PieceFrame {
            index: req.index,
            wire,
        }))
    }
}

/// A [`PieceSource`] backed by one peer's gRPC piece-exchange. Built by querying
/// the peer's manifest (which also yields the peer's piece bitfield); pieces are
/// then pulled with `GetPiece`.
///
/// [`fetch_piece`](PieceSource::fetch_piece) is synchronous (the swarm download
/// loop is sync), so it bridges the async client through a runtime
/// [`Handle::block_on`](tokio::runtime::Handle::block_on). The download loop must
/// therefore run on a blocking thread (`spawn_blocking`), never a runtime worker.
pub struct GrpcPieceSource {
    node: NodeId,
    descriptor: SegmentDescriptorRef,
    bitfield: PieceBitfield,
    candidate: SourceCandidate,
    client: SegmentTransferServiceClient<Channel>,
    links: PeerLinks,
    handle: tokio::runtime::Handle,
}

impl GrpcPieceSource {
    /// Query `peer` for the described segment's manifest + piece bitfield over
    /// `links`, returning the source (ready to pull pieces) and the manifest
    /// the caller drives [`swarm_download`](coordinode_swarm::swarm_download)
    /// with.
    ///
    /// `candidate` carries this peer's source-selection metadata (utilization,
    /// bandwidth, locality, tit-for-tat) from the caller's view. Must be called
    /// from within a tokio runtime (it captures the current
    /// [`Handle`](tokio::runtime::Handle) for
    /// [`fetch_piece`](PieceSource::fetch_piece)).
    ///
    /// # Errors
    /// [`Status`] if the peer cannot be dialed, the manifest RPC fails, or the
    /// reply is malformed.
    pub async fn connect(
        node: NodeId,
        links: &PeerLinks,
        peer: &PeerTarget,
        descriptor: SegmentDescriptorRef,
        candidate: SourceCandidate,
    ) -> Result<(Self, SegmentManifest), Status> {
        let channel = links
            .connections
            .channel(peer)
            .map_err(|e| Status::unavailable(e.to_string()))?;
        let mut client = SegmentTransferServiceClient::new(channel);
        let reply = client
            .get_segment_manifest(links.request(SegmentManifestRequest {
                segment: Some(descriptor.clone()),
            }))
            .await?
            .into_inner();
        let header = reply
            .manifest
            .ok_or_else(|| Status::data_loss("manifest reply missing manifest"))?;
        let manifest = manifest_from_header(&header).map_err(Status::internal)?;
        let bitfield = PieceBitfield::from_le_bytes(&reply.piece_bitfield, manifest.piece_count());
        let handle = tokio::runtime::Handle::current();
        Ok((
            Self {
                node,
                descriptor,
                bitfield,
                candidate,
                client,
                links: links.clone(),
                handle,
            },
            manifest,
        ))
    }
}

impl PieceSource for GrpcPieceSource {
    fn node(&self) -> NodeId {
        self.node
    }

    fn bitfield(&self) -> PieceBitfield {
        self.bitfield.clone()
    }

    fn candidate(&self) -> SourceCandidate {
        self.candidate
    }

    fn fetch_piece(&self, index: PieceIndex) -> SwarmResult<Vec<u8>> {
        let mut client = self.client.clone();
        let req = self.links.request(PieceRequest {
            segment: Some(self.descriptor.clone()),
            index,
        });
        let frame = self
            .handle
            .block_on(async move { client.get_piece(req).await })
            .map_err(|e| SwarmError::Source(format!("get_piece {index}: {e}")))?
            .into_inner();
        Ok(frame.wire)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
