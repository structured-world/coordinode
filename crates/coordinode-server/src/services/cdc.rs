//! gRPC ChangeStreamService: CE change data capture as logical events.
//!
//! Reads the Raft log's committed units, only those this node has applied:
//! the log also holds entries that are not committed yet, which a later
//! leader may truncate and replace. Each unit is projected into its logical
//! events (puts, patches and removals of nodes and relationships) by the
//! storage engine's change feed, filtered by the subscription's interest and
//! streamed in batches with the cursor after them. A caught-up stream sleeps
//! until this node applies another entry or its registration changes; a
//! stream reads and writes nothing to the log.
//!
//! Every stream reads as a consumer registered in the
//! [`ShardConsumerRegistry`] with the retention policy its client chose. The
//! registration outlives the connection: a client reconnects to the same
//! incarnation, and ends it with `CancelSubscription`. Its checkpoint moves
//! only on `AcknowledgeSubscription`, the client's statement that it holds
//! the units before a cursor: sending a batch, or a cursor naming where to
//! read, releases nothing.
//!
//! In embedded mode (no Raft) nothing is applied from a Raft log and the
//! stream is empty: no error.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Request, Response, Status};

use coordinode_core::budget::QueryBudget;
use coordinode_core::operations::{ChangeStreamTransport, ChangeStreamWait};
use coordinode_core::schema::label_id::LabelId;
use coordinode_modality::change_interest::{InterestRefusal, resolve_change_interest};
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::storage::raft_oplog_dirs;
use coordinode_replicate::{
    ConsumerKind, ConsumerRegistration, ConsumerRetentionPolicy, InitialSeqno, RegisteredHandle,
    RegistrationWatch, RegistryError, RetentionPressure, SeqnoConsumerRegistry,
    ShardConsumerRegistry, TopologyScope,
};
use coordinode_storage::engine::change_feed::{
    self as feed, ChangeCursor, CursorError, Interest, OwnedTarget,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::error::StorageError;

use super::error_details::{Reason, status_with_reason};
use crate::proto::replication::cdc::{
    AcknowledgeSubscriptionRequest, AcknowledgeSubscriptionResponse, CancelSubscriptionRequest,
    CancelSubscriptionResponse, ChangeAction, ChangeBatch, ChangeDelivery,
    ChangeInterest as ProtoInterest, ChangeUnit, ConsumerRetention, Label, LogicalChange,
    NodeTarget, RelationshipTarget, ScopeTarget, SubscribeRequest,
    change_stream_service_server::ChangeStreamService, consumer_retention, logical_change,
};

/// One past the last Raft log entry this node has applied, `0` when none:
/// the exclusive bound of what a change stream may send.
pub type AppliedFrontier = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Changes whenever the [`AppliedFrontier`] may have moved; `None` when it
/// never moves (no Raft log).
pub type AppliedSignal = Option<tokio::sync::watch::Receiver<u64>>;

/// Response metadata key carrying the registration's incarnation, which the
/// client passes to resume it and to cancel it.
pub const INCARNATION_METADATA: &str = "x-coordinode-consumer-incarnation";

/// gRPC CDC service for one shard.
pub struct ChangeEventServiceImpl {
    /// The shard whose Raft log the service streams.
    shard_id: u32,
    /// The store applying that log: it projects the units and names their
    /// labels.
    engine: Arc<StorageEngine>,
    /// Every directory holding segments of that log.
    oplog_dirs: Vec<PathBuf>,
    registry: ShardConsumerRegistry,
    /// Bound of the entries a stream may send.
    applied: AppliedFrontier,
    /// Wakes a caught-up stream when the bound moves.
    applied_changes: AppliedSignal,
    /// Read pacing of every stream.
    tuning: CdcStreamTuning,
    /// The streams delivering now, of either transport.
    live: Arc<LiveStreams>,
    /// Who a client call acts as.
    access: Arc<crate::client_access::ClientAccess>,
}

/// Refuse a principal that may not read `engine`'s namespace now; the
/// trusted host reads every one.
fn admit_reader(
    engine: &StorageEngine,
    reader: Option<&coordinode_core::access::PrincipalId>,
) -> Result<(), Status> {
    let Some(principal) = reader else {
        return Ok(());
    };
    coordinode_storage::engine::access::may_read(engine.deployment(), principal, engine.namespace())
        .map_err(|e| Status::internal(format!("the access catalog: {e}")))?
        .map_err(|refusal| {
            super::access_refused_status(
                "the change stream's principal may not read the namespace".to_owned(),
                &refusal,
            )
        })
}

impl ChangeEventServiceImpl {
    /// Every change stream this node delivers now, of either transport.
    pub fn change_streams(&self) -> Vec<coordinode_core::operations::ChangeStreamSnapshot> {
        self.live.snapshot(Some((self.applied)()))
    }

    /// A service streaming shard `shard_id`'s Raft log, applied by `engine`,
    /// from `oplog_dirs` (see `coordinode_raft::storage::raft_oplog_dirs`),
    /// up to `applied`, which `applied_changes` signals moving.
    pub fn new(
        shard_id: u32,
        engine: Arc<StorageEngine>,
        oplog_dirs: Vec<PathBuf>,
        registry: ShardConsumerRegistry,
        applied: AppliedFrontier,
        applied_changes: AppliedSignal,
    ) -> Self {
        Self {
            shard_id,
            engine,
            oplog_dirs,
            registry,
            applied,
            applied_changes,
            tuning: CdcStreamTuning::default(),
            live: Arc::default(),
            // The embedding host's own streams; a server names its clients'
            // access with `with_client_access`.
            access: Arc::new(crate::client_access::ClientAccess::Trusted),
        }
    }

    /// The same service authenticating its clients' calls by `access`.
    pub(crate) fn with_client_access(
        self,
        access: Arc<crate::client_access::ClientAccess>,
    ) -> Self {
        Self { access, ..self }
    }

    /// The same service pacing its streams by `tuning`; the store holds
    /// `tuning.buffer_bytes` of decoded log entries for its streams.
    pub fn with_tuning(self, tuning: CdcStreamTuning) -> Self {
        self.engine.set_change_feed_cache_bytes(tuning.buffer_bytes);
        Self { tuning, ..self }
    }

    /// A service streaming shard 0's Raft log of `node`, whose store is
    /// `engine`, as the node applies it.
    ///
    /// # Errors
    ///
    /// No endpoint of `engine` is eligible to hold the oplog.
    pub fn for_raft_node(
        engine: &Arc<StorageEngine>,
        node: Arc<RaftNode>,
        registry: ShardConsumerRegistry,
    ) -> std::io::Result<Self> {
        let dirs = raft_oplog_dirs(engine, 0)?.all;
        let changes = node.subscribe_applied();
        Ok(Self::new(
            0,
            Arc::clone(engine),
            dirs,
            registry,
            Arc::new(move || node.applied_through()),
            Some(changes),
        ))
    }
}

/// This node's live operations as introspection reads them: its client
/// sessions from their registry and its change streams from the service
/// that delivers them, both read on demand.
pub struct NodeOperations {
    sessions: Arc<coordinode_session::SessionRegistry>,
    streams: Arc<ChangeEventServiceImpl>,
}

impl NodeOperations {
    /// The operations of `sessions` and of the streams `streams` delivers.
    pub fn new(
        sessions: Arc<coordinode_session::SessionRegistry>,
        streams: Arc<ChangeEventServiceImpl>,
    ) -> Self {
        Self { sessions, streams }
    }
}

impl coordinode_core::operations::OperationsView for NodeOperations {
    fn sessions(&self) -> Vec<coordinode_core::operations::SessionSnapshot> {
        self.sessions.sessions()
    }

    fn change_streams(&self) -> Vec<coordinode_core::operations::ChangeStreamSnapshot> {
        self.streams.change_streams()
    }
}

/// The retention policy a registering request chose, refused when it chose
/// none.
fn retention(proto: Option<ConsumerRetention>) -> Result<ConsumerRetentionPolicy, Status> {
    let policy = proto.and_then(|r| r.policy).ok_or_else(|| {
        Status::invalid_argument(
            "registering a consumer requires a retention policy, strict or ordinary",
        )
    })?;
    Ok(match policy {
        consumer_retention::Policy::Strict(_) => ConsumerRetentionPolicy::Strict,
        consumer_retention::Policy::Ordinary(_) => ConsumerRetentionPolicy::Ordinary,
    })
}

/// How a change stream paces its reads (`cdc_batch_size`,
/// `cdc_buffer_bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CdcStreamTuning {
    /// Most log entries read and sent per batch (back-pressure).
    pub batch_size: NonZeroUsize,
    /// Most bytes of log entries the streams' shared reader keeps in memory
    /// for streams that have not passed them yet (`cdc_buffer_bytes`); a
    /// stream further behind reads from the log. It also bounds what one
    /// stream holds at a time: one read's events and their wire form, until
    /// the transport takes the batch; a larger unit is sent in fragments.
    pub buffer_bytes: usize,
}

impl Default for CdcStreamTuning {
    fn default() -> Self {
        Self {
            batch_size: const {
                match NonZeroUsize::new(256) {
                    Some(n) => n,
                    None => unreachable!(),
                }
            },
            buffer_bytes: DEFAULT_CDC_BUFFER_BYTES,
        }
    }
}

/// Default of [`CdcStreamTuning::buffer_bytes`]: 64 MiB.
pub const DEFAULT_CDC_BUFFER_BYTES: usize = 64 << 20;

/// The client status for a registry refusal.
fn registry_status(e: RegistryError) -> Status {
    let message = e.to_string();
    match e {
        RegistryError::EmptyConsumerId
        | RegistryError::ConsumerIdTooLong { .. }
        | RegistryError::UnsupportedScope(_) => Status::invalid_argument(message),
        RegistryError::AlreadyRegistered { .. } => Status::already_exists(message),
        RegistryError::UnknownConsumer(_) => Status::not_found(message),
        RegistryError::Terminated {
            incarnation,
            reason,
            checkpoint,
            retained_from,
            ..
        } => status_with_reason(
            Code::FailedPrecondition,
            message,
            Reason::ConsumerTerminated,
            [
                ("incarnation", incarnation.to_string()),
                ("reason", format!("{reason:?}")),
                ("checkpoint", checkpoint.to_string()),
                ("retainedFrom", retained_from.to_string()),
            ],
        ),
        RegistryError::StaleIncarnation {
            handle, current, ..
        } => status_with_reason(
            Code::FailedPrecondition,
            message,
            Reason::ConsumerTerminated,
            [
                ("incarnation", handle.to_string()),
                ("current_incarnation", current.to_string()),
            ],
        ),
        RegistryError::RetentionLost { checkpoint, floor } => status_with_reason(
            Code::FailedPrecondition,
            format!("change stream retention lost: {message}"),
            Reason::RetentionLost,
            [
                ("requested_index", checkpoint.to_string()),
                ("first_retained_index", floor.to_string()),
            ],
        ),
        RegistryError::Backpressure(pressure) => {
            let cause = match &pressure {
                RetentionPressure::WritePressure => "writePressure",
                RetentionPressure::FreeSpace => "freeSpace",
                RetentionPressure::Footprint { .. } => "footprint",
                RetentionPressure::Unknown(_) => "unknown",
            };
            let mut metadata = vec![("pressure", cause.to_string())];
            if let RetentionPressure::Footprint { endpoint_id } = pressure {
                metadata.push(("endpointId", endpoint_id));
            }
            status_with_reason(
                Code::ResourceExhausted,
                message,
                Reason::WriteBackpressure,
                metadata,
            )
        }
        RegistryError::NotLeader { leader_id } => status_with_reason(
            Code::Unavailable,
            message,
            Reason::NotLeader,
            leader_id.map(|id| ("leader_id", id.to_string())),
        ),
        RegistryError::Replication(_) => Status::internal(message),
    }
}

/// The client status for a read of the feed that failed at log `index`.
fn read_status(e: StorageError, index: u64) -> Status {
    match e {
        StorageError::RetentionLost {
            requested,
            first_retained,
        } => registry_status(RegistryError::RetentionLost {
            checkpoint: requested,
            floor: first_retained,
        }),
        StorageError::ChangeFeedUnsupported { reason } => status_with_reason(
            Code::FailedPrecondition,
            format!("the change stream cannot read on: {reason}"),
            Reason::ChangeFeedUnsupported,
            [("log_index", index.to_string())],
        ),
        StorageError::ChangeCursor(e) => Status::invalid_argument(e.to_string()),
        e => Status::internal(e.to_string()),
    }
}

/// Run a blocking registry call off the async runtime: each one commits a
/// transaction and waits on its durability.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, RegistryError> + Send + 'static,
) -> Result<T, Status> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| Status::internal(format!("registry task: {e}")))?
        .map_err(registry_status)
}

/// The namespace a change stream call names, required: a stream reads one
/// namespace's changes, as every tenant-data call works in one.
fn named_namespace(metadata: &tonic::metadata::MetadataMap) -> Result<String, Status> {
    super::namespace::from_metadata(metadata)?.ok_or_else(|| {
        super::cypher::db_error_to_status(coordinode_embed::DatabaseError::NamespaceRequired)
    })
}

#[tonic::async_trait]
impl ChangeStreamService for ChangeEventServiceImpl {
    type SubscribeStream =
        Pin<Box<dyn tokio_stream::Stream<Item = Result<ChangeBatch, Status>> + Send>>;

    async fn subscribe(
        &self,
        request: Request<SubscribeRequest>,
    ) -> Result<Response<Self::SubscribeStream>, Status> {
        let reader = self.reader(&request)?;
        let namespace = named_namespace(request.metadata())?;
        // The stream's slot keeps one batch on its way at a time; the
        // channel holds it, or the error that ends the stream.
        let (tx, rx) = mpsc::channel::<Outgoing<Result<ChangeBatch, Status>>>(1);
        let peer = request
            .remote_addr()
            .or_else(|| {
                request
                    .extensions()
                    .get::<coordinode_wire::peer::PeerConnectInfo>()
                    .and_then(|info| info.remote)
            })
            .map(|a| a.to_string())
            .unwrap_or_default();
        let opened = self
            .open(
                &namespace,
                reader,
                &peer,
                request.into_inner(),
                Delivery::Stream { tx },
            )
            .await?;
        // The transport takes each message here, which returns its slot.
        let stream: Pin<Box<dyn tokio_stream::Stream<Item = Result<ChangeBatch, Status>> + Send>> =
            Box::pin(ReceiverStream::new(rx).map(Outgoing::into_inner));
        let mut response = Response::new(stream);
        if let Some(incarnation) = opened.incarnation {
            response.metadata_mut().insert(
                INCARNATION_METADATA,
                incarnation
                    .to_string()
                    .parse()
                    .map_err(|e| Status::internal(format!("incarnation metadata: {e}")))?,
            );
        }
        Ok(response)
    }

    async fn cancel_subscription(
        &self,
        request: Request<CancelSubscriptionRequest>,
    ) -> Result<Response<CancelSubscriptionResponse>, Status> {
        let reader = self.reader(&request)?;
        let namespace = named_namespace(request.metadata())?;
        self.cancel(&namespace, reader.as_ref(), request.into_inner())
            .await?;
        Ok(Response::new(CancelSubscriptionResponse {}))
    }

    async fn acknowledge_subscription(
        &self,
        request: Request<AcknowledgeSubscriptionRequest>,
    ) -> Result<Response<AcknowledgeSubscriptionResponse>, Status> {
        let reader = self.reader(&request)?;
        let namespace = named_namespace(request.metadata())?;
        self.acknowledge(&namespace, reader.as_ref(), request.into_inner())
            .await?;
        Ok(Response::new(AcknowledgeSubscriptionResponse {}))
    }
}

impl ChangeEventServiceImpl {
    /// The principal `request` acts as, `None` for explicitly trusted
    /// access.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for a request that proves no principal where one is
    /// required.
    fn reader<T>(
        &self,
        request: &Request<T>,
    ) -> Result<Option<coordinode_core::access::PrincipalId>, Status> {
        Ok(self
            .access
            .authenticate_request(request)?
            .principal()
            .map(|authenticated| authenticated.principal.clone()))
    }
}

/// The interest a request names, bound to the labels its names are bound to
/// now.
fn interest(engine: &StorageEngine, proto: Option<ProtoInterest>) -> Result<Interest, Status> {
    let proto = proto.unwrap_or_default();
    let labels = proto.labels.map(|l| l.names);
    let edge_types = proto.edge_types.map(|t| t.names);
    let resolved = resolve_change_interest(engine, labels.as_deref(), edge_types.as_deref())
        .map_err(|e| Status::internal(format!("the catalog: {e}")))?;
    resolved
        .map(|resolved| resolved.with_blobs(proto.blobs))
        .map_err(|refusal| match refusal {
            InterestRefusal::Unbound(_) => Status::invalid_argument(refusal.to_string()),
        })
}

/// Whether `cursor` was read with `proto`, by name: the names its labels
/// were created under, so a cursor of a label since dropped, its name bound
/// to another label, still matches the request it was read with.
fn read_with(
    engine: &StorageEngine,
    cursor: &ChangeCursor,
    proto: Option<ProtoInterest>,
) -> Result<bool, Status> {
    let proto = proto.unwrap_or_default();
    let read = cursor.interest();
    let sorted = |mut names: Vec<String>| {
        names.sort_unstable();
        names.dedup();
        names
    };
    let labels = match read.labels() {
        None => None,
        Some(ids) => {
            let store = LocalSchemaStore::new(engine);
            let mut names = Vec::with_capacity(ids.len());
            for &id in ids {
                let name = store
                    .label_name(id)
                    .map_err(|e| Status::internal(format!("the catalog: {e}")))?
                    .ok_or_else(|| {
                        Status::invalid_argument(format!(
                            "the cursor names label {id}, never bound"
                        ))
                    })?;
                names.push(name);
            }
            Some(sorted(names))
        }
    };
    let edge_types = read.edge_types().map(|types| {
        sorted(
            types
                .iter()
                .map(|t| String::from_utf8_lossy(t).into_owned())
                .collect(),
        )
    });
    Ok(labels == proto.labels.map(|l| sorted(l.names))
        && edge_types == proto.edge_types.map(|t| sorted(t.names))
        && read.blobs() == proto.blobs)
}

/// The registry's name of a namespace's consumer: consumers of different
/// namespaces never share a registration, so one tenant can neither resume,
/// acknowledge nor cancel another's under the same id.
fn consumer_key(engine: &StorageEngine, consumer_id: &str) -> String {
    format!("{}:{consumer_id}", engine.namespace().as_raw())
}

/// Refuse a cursor of another history than `engine`'s: a deployment's
/// positions mean nothing in another's.
fn same_history(engine: &StorageEngine, cursor: &ChangeCursor) -> Result<(), Status> {
    let history = engine
        .cut_history()
        .map_err(|e| Status::internal(format!("history: {e}")))?;
    if history == Some(cursor.history()) {
        Ok(())
    } else {
        Err(Status::invalid_argument(
            CursorError::OtherHistory.to_string(),
        ))
    }
}

/// Refuse a cursor read in another namespace than `engine`'s, or bound to
/// none: every cursor this service hands out names its namespace, and one
/// naming none would follow every namespace's units. Cursor bytes are not
/// sealed, so a client can write either.
fn same_namespace(engine: &StorageEngine, cursor: &ChangeCursor) -> Result<(), Status> {
    if cursor.interest().namespace() == Some(engine.namespace()) {
        Ok(())
    } else {
        Err(Status::invalid_argument(
            "the cursor was not read in the namespace the call names",
        ))
    }
}

impl ChangeEventServiceImpl {
    /// The store bound to the namespace called `namespace`.
    fn engine_in(&self, namespace: &str) -> Result<Arc<StorageEngine>, Status> {
        use coordinode_storage::error::StorageError;
        match self.engine.deployment().engine_named(namespace) {
            Ok(engine) => Ok(Arc::new(engine)),
            Err(StorageError::NoSuchNamespace { .. } | StorageError::UnknownNamespace { .. }) => {
                Err(super::cypher::db_error_to_status(
                    coordinode_embed::DatabaseError::UnknownNamespace(namespace.to_owned()),
                ))
            }
            Err(e) => Err(Status::internal(format!("namespace {namespace}: {e}"))),
        }
    }

    /// Open the stream `req` asks for in `namespace` and start delivering
    /// its units to `delivery`: an ordinary watch, which registers nothing,
    /// or, for a request naming a consumer, a stream read as that
    /// registration, registered or resumed here. The client gets the cursor
    /// the stream starts at before any batch.
    ///
    /// # Errors
    ///
    /// The request is malformed, names a namespace the deployment does not
    /// hold, the registry refuses it, or the log no longer holds where it
    /// starts.
    pub(crate) async fn open(
        &self,
        namespace: &str,
        reader: Option<coordinode_core::access::PrincipalId>,
        peer: &str,
        req: SubscribeRequest,
        delivery: Delivery,
    ) -> Result<Opened, Status> {
        let shard_id = self.shard_id;
        let ordinary = req.consumer_id.is_empty();
        // What the stream is listed as while it delivers, from what the open
        // knows before it moves the request and the delivery on.
        let (transport, credit) = match &delivery {
            Delivery::Stream { .. } => (ChangeStreamTransport::Stream, None),
            Delivery::Session { credit, .. } => {
                (ChangeStreamTransport::Session, Some(Arc::clone(credit)))
            }
        };
        let listed = Listed {
            transport,
            namespace: namespace.to_owned(),
            peer: peer.to_owned(),
            consumer: (!ordinary).then(|| req.consumer_id.clone()),
            credit,
        };
        if ordinary && (req.incarnation != 0 || req.retention.is_some()) {
            return Err(Status::invalid_argument(
                "an incarnation or a retention policy belongs to a named registration: \
                 name the consumer, or open an ordinary watch with neither",
            ));
        }
        let engine = self.engine_in(namespace)?;
        // Before the stream tells anything of the namespace, its cursor or a
        // registration included; each batch is checked again as it goes.
        admit_reader(&engine, reader.as_ref())?;
        // A cursor reads what it was read with: the labels it names, by
        // identity, even when one was dropped and its name bound again.
        let (start, interest) = if req.cursor.is_empty() {
            (None, interest(&engine, req.interest)?)
        } else {
            let cursor = ChangeCursor::from_bytes(&req.cursor)
                .map_err(|e| Status::invalid_argument(format!("cursor: {e}")))?;
            // Checked before anything is confirmed or registered: a stream
            // waiting for credit would otherwise accept it until it reads.
            same_history(&engine, &cursor)?;
            same_namespace(&engine, &cursor)?;
            if !read_with(&engine, &cursor, req.interest)? {
                return Err(Status::invalid_argument(
                    "the cursor was read with another interest than the request's",
                ));
            }
            let interest = cursor.interest().clone();
            (Some(cursor), interest)
        };

        if ordinary {
            // A fresh watch starts after everything this node has applied
            // now: a commit racing the open is behind it or delivered after
            // it, and nothing older is replayed.
            let cursor = match start {
                Some(cursor) => cursor,
                None => engine
                    .change_cursor_at((self.applied)(), interest)
                    .map_err(|e| Status::internal(format!("change cursor: {e}")))?,
            };
            return self
                .start(engine, reader, cursor, None, delivery, listed)
                .await;
        }

        let registry = self.registry.clone();
        let consumer_id = consumer_key(&engine, &req.consumer_id);
        let handle = if req.incarnation == 0 {
            let retention = retention(req.retention)?;
            let reg = ConsumerRegistration {
                consumer_id,
                kind: ConsumerKind::OplogEvents,
                scope: TopologyScope::Shard(shard_id as u16),
                initial_seqno: start
                    .as_ref()
                    .map_or(InitialSeqno::FromEarliestRetained, |c| {
                        InitialSeqno::At(c.position())
                    }),
                retention,
            };
            let registry = registry.clone();
            blocking(move || registry.register(reg)).await?
        } else {
            let registry = registry.clone();
            let incarnation = req.incarnation;
            blocking(move || registry.resume(&consumer_id, incarnation)).await?
        };

        // A cursor continues where it stands, inside a transaction too.
        // Without one a resumed stream starts where its registration stands;
        // a registered one already started at the oldest retained entry,
        // which is its checkpoint.
        let cursor = match start {
            Some(cursor) => cursor,
            None => {
                let (registry, handle) = (registry.clone(), handle.clone());
                let from = blocking(move || registry.check_retention(&handle)).await?;
                engine
                    .change_cursor_at(from, interest)
                    .map_err(|e| Status::internal(format!("change cursor: {e}")))?
            }
        };

        let registration = Registration {
            watch: registry.watch(&handle),
            registry,
            handle,
        };
        self.start(engine, reader, cursor, Some(registration), delivery, listed)
            .await
    }

    /// Hand the client the cursor the stream starts at and start reading
    /// from it.
    async fn start(
        &self,
        engine: Arc<StorageEngine>,
        reader: Option<coordinode_core::access::PrincipalId>,
        cursor: ChangeCursor,
        registration: Option<Registration>,
        delivery: Delivery,
        listed: Listed,
    ) -> Result<Opened, Status> {
        let opened = Opened {
            incarnation: registration.as_ref().map(|r| r.handle.incarnation()),
            cursor: cursor.to_bytes(),
        };
        if delivery.start_at(opened.cursor.clone()).await.is_err() {
            // The client left during the open: nothing to deliver.
            return Ok(opened);
        }
        let follower = engine.follow_changes_log(&self.oplog_dirs, cursor.interest());
        let live = self.live.start(LiveStreamInfo {
            transport: listed.transport,
            namespace: listed.namespace,
            peer: listed.peer,
            consumer: listed.consumer,
            interest: render_interest(&engine, cursor.interest()),
            start: cursor.position(),
            credit: listed.credit,
        });
        tokio::spawn(stream_consumer(StreamState {
            live,
            engine,
            reader,
            registration,
            cursor,
            follower,
            oplog_dirs: Arc::from(self.oplog_dirs.as_slice()),
            slot: Arc::new(Semaphore::new(1)),
            delivery,
            applied: Arc::clone(&self.applied),
            applied_changes: self.applied_changes.clone(),
            tuning: self.tuning,
        }));
        Ok(opened)
    }

    /// End the registration `req` names.
    ///
    /// # Errors
    ///
    /// The request is malformed, or the registry refuses it.
    pub(crate) async fn cancel(
        &self,
        namespace: &str,
        reader: Option<&coordinode_core::access::PrincipalId>,
        req: CancelSubscriptionRequest,
    ) -> Result<(), Status> {
        if req.consumer_id.is_empty() {
            return Err(Status::invalid_argument("cancelling needs a consumer_id"));
        }
        let engine = self.engine_in(namespace)?;
        admit_reader(&engine, reader)?;
        let registry = self.registry.clone();
        let handle =
            RegisteredHandle::new(consumer_key(&engine, &req.consumer_id), req.incarnation);
        blocking(move || registry.unregister(handle)).await
    }

    /// Record that the consumer `req` names holds its units before the
    /// cursor it gives.
    ///
    /// # Errors
    ///
    /// The request is malformed, names a cursor of another history or past
    /// what this node has applied, or the registry refuses it.
    pub(crate) async fn acknowledge(
        &self,
        namespace: &str,
        reader: Option<&coordinode_core::access::PrincipalId>,
        req: AcknowledgeSubscriptionRequest,
    ) -> Result<(), Status> {
        if req.consumer_id.is_empty() {
            return Err(Status::invalid_argument(
                "acknowledging needs a consumer_id",
            ));
        }
        if req.cursor.is_empty() {
            return Err(Status::invalid_argument("acknowledging needs a cursor"));
        }
        let engine = self.engine_in(namespace)?;
        admit_reader(&engine, reader)?;
        let cursor = ChangeCursor::from_bytes(&req.cursor)
            .map_err(|e| Status::invalid_argument(format!("cursor: {e}")))?;
        same_namespace(&engine, &cursor)?;
        same_history(&engine, &cursor)?;
        let index = cursor.position();
        // Nothing past what this node applied was sent, so a cursor beyond
        // it is not a statement about held units and releases nothing.
        let applied = (self.applied)();
        if index > applied {
            return Err(Status::invalid_argument(format!(
                "cursor position {index} is past the last entry this node applied ({applied})"
            )));
        }
        let registry = self.registry.clone();
        let handle =
            RegisteredHandle::new(consumer_key(&engine, &req.consumer_id), req.incarnation);
        // Monotonic: an earlier position than one already acknowledged keeps
        // the later one.
        blocking(move || registry.checkpoint(&handle, index)).await
    }
}

/// What a stream is listed as while it delivers, known at its open.
struct Listed {
    transport: ChangeStreamTransport,
    namespace: String,
    peer: String,
    consumer: Option<String>,
    credit: Option<Arc<Credit>>,
}

/// `interest` as `SHOW CHANGE STREAMS` reports it: the labels and
/// relationship types it follows by name (`*` for all), and blobs when it
/// follows them. A label the catalog no longer names shows by its id.
fn render_interest(engine: &StorageEngine, interest: &Interest) -> String {
    let store = LocalSchemaStore::new(engine);
    let labels = match interest.labels() {
        None => "*".to_owned(),
        Some(ids) => ids
            .iter()
            .map(|&id| {
                store
                    .label_name(id)
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| format!("#{}", id.get()))
            })
            .collect::<Vec<_>>()
            .join(","),
    };
    let edge_types = match interest.edge_types() {
        None => "*".to_owned(),
        Some(types) => types
            .iter()
            .map(|t| String::from_utf8_lossy(t).into_owned())
            .collect::<Vec<_>>()
            .join(","),
    };
    let blobs = if interest.blobs() { " blobs" } else { "" };
    format!("labels [{labels}] types [{edge_types}]{blobs}")
}

/// What an opened stream tells its client before any batch.
pub(crate) struct Opened {
    /// The registration's incarnation; `None` for an ordinary watch.
    pub(crate) incarnation: Option<u64>,
    /// The cursor the stream starts at.
    pub(crate) cursor: Vec<u8>,
}

/// The registration an explicitly named stream reads as.
struct Registration {
    registry: ShardConsumerRegistry,
    handle: RegisteredHandle,
    /// Tells when a write to the registration applied, the only time it
    /// can have ended.
    watch: RegistrationWatch,
}

impl Registration {
    /// Wait until a write to the registration applies; never for a stream
    /// without one.
    async fn changed(registration: &mut Option<Self>) {
        match registration {
            Some(registration) => registration.watch.wait().await,
            None => std::future::pending().await,
        }
    }
}

/// Everything one stream's task owns.
struct StreamState {
    /// The stream's place among those delivering now, given up as the task
    /// ends.
    live: LiveGuard,
    engine: Arc<StorageEngine>,
    /// The principal the stream reads for, admitted again before each batch
    /// goes: a revocation ends the stream before it discloses more. `None`
    /// for explicitly trusted access.
    reader: Option<coordinode_core::access::PrincipalId>,
    /// The registration a named stream reads as; `None` for an ordinary
    /// watch, which owns nothing on the source.
    registration: Option<Registration>,
    /// Where the stream reads next.
    cursor: ChangeCursor,
    /// The stream follows its cursor's interest while it runs: the streams
    /// of one interest select each unit once between them.
    follower: coordinode_storage::engine::decoded_log::ChangeFollower,
    /// The directories of the log the stream reads, through the entries the
    /// store decodes once for every stream of it.
    oplog_dirs: Arc<[PathBuf]>,
    /// The one batch of the stream on its way: taken before a read, held by
    /// the batch until the transport takes it. A stream holds one read's
    /// memory at a time, the batch it builds or the one it sent.
    slot: Arc<Semaphore>,
    /// Where the batches go.
    delivery: Delivery,
    applied: AppliedFrontier,
    applied_changes: AppliedSignal,
    tuning: CdcStreamTuning,
}

/// Read the log for one stream until the client leaves, the registration
/// ends, or the log no longer holds what the stream needs. Leaving does not
/// end the registration: the client resumes it.
async fn stream_consumer(mut s: StreamState) {
    // Counted while this task runs, whichever way it ends.
    let _open = OpenStream::count(&s.delivery);
    if !s.delivery.opened().await {
        return;
    }
    loop {
        // Client cancelled (channel closed).
        if s.delivery.is_closed() {
            break;
        }
        s.mark_applied_seen();
        if s.registration_ended().await {
            break;
        }
        let (room, slot) = match s.take_room().await {
            Step::Go(taken) => taken,
            Step::Again => continue,
            Step::Stop => break,
        };

        let read_from = s.cursor.position();
        let until = (s.applied)();
        let Some((batch, next)) = s.read(read_from, until, room).await else {
            break;
        };
        let progress = s.advance(next, read_from, until);
        // Sending is not delivery: the registration moves only when the
        // client acknowledges. A batch whose entries carried no unit still
        // moves the cursor, so a client whose interest matches little can
        // acknowledge past them. A read that found nothing gives its slot
        // back.
        // Delivered once the transport takes it: entries before the cursor,
        // the one it stopped inside excepted. A cursor between two units of
        // an entry stopped at a transaction's boundary, not inside one.
        let goes_on = match progress {
            None => s.wait_applied().await,
            Some((entries, more)) => s.deliver(batch, slot, entries, more).await,
        };
        if !goes_on {
            break;
        }
    }
}

/// What a step of a stream's loop leaves it to do.
enum Step<T> {
    /// Go on with what the step produced.
    Go(T),
    /// A write to the registration applied while the step waited: start the
    /// iteration over, so an ended registration is refused first.
    Again,
    /// The stream ends.
    Stop,
}

impl StreamState {
    /// Mark the applied frontier seen, before the read: an entry applied
    /// after it wakes the wait that follows a read that caught up.
    fn mark_applied_seen(&mut self) {
        if let Some(changes) = self.applied_changes.as_mut() {
            changes.borrow_and_update();
        }
    }

    /// Move the cursor to `next`, read from `read_from` with the applied
    /// bound `until`: the credit the read used and whether more follows, or
    /// `None` when the read caught up and moved nothing.
    fn advance(&mut self, next: ChangeCursor, read_from: u64, until: u64) -> Option<(u64, bool)> {
        let read_to = next.position();
        // A read stopped inside a transaction moves the cursor inside its
        // entry, not past it.
        let caught_up = next == self.cursor;
        // Every entry read uses credit, whether or not it carried a unit; a
        // fragment of one uses one.
        let entries = (read_to - read_from).max(u64::from(!caught_up));
        // Applied entries left past the read, or the rest of a transaction:
        // the room, not the log, ended it.
        let more = read_to < until || !next.at_entry_start();
        self.cursor = next;
        (!caught_up).then_some((entries, more))
    }

    /// Whether the registration has ended; the client is told why.
    ///
    /// An ended registration is a clean refusal rather than a silent gap. It
    /// ends only through a write to its record, so the record is read again
    /// only after one applied; history the log no longer holds is refused by
    /// the read itself, the only check an ordinary watch needs.
    async fn registration_ended(&mut self) -> bool {
        let Some(registration) = self.registration.as_mut() else {
            return false;
        };
        if !registration.watch.changed() {
            return false;
        }
        let check = {
            let (registry, handle) = (registration.registry.clone(), registration.handle.clone());
            blocking(move || registry.check_retention(&handle)).await
        };
        match check {
            Ok(_) => false,
            Err(status) => {
                self.delivery.fail(status).await;
                true
            }
        }
    }

    /// Room for the next batch and the stream's slot for it.
    ///
    /// What the client takes now: a session subscription waits here for
    /// credit. A write to the registration wakes the wait, so one that ended
    /// it is refused without credit being granted; nothing is taken from the
    /// credit by waiting. The slot is taken before anything of the next batch
    /// is read: the batch before it has left for the transport.
    async fn take_room(&mut self) -> Step<(usize, OwnedSemaphorePermit)> {
        if self.delivery.out_of_credit() {
            self.live.stream().waits(ChangeStreamWait::Credit);
        }
        let room = tokio::select! {
            room = self.delivery.room(self.tuning.batch_size.get()) => room,
            () = Registration::changed(&mut self.registration) => return Step::Again,
        };
        let Some(room) = room else {
            return Step::Stop;
        };
        if self.slot.available_permits() == 0 {
            self.live.stream().waits(ChangeStreamWait::Transport);
        }
        let slot = tokio::select! {
            slot = self.delivery.slot(&self.slot) => slot,
            () = Registration::changed(&mut self.registration) => return Step::Again,
        };
        let Some(slot) = slot else {
            return Step::Stop;
        };
        self.live.stream().waits(ChangeStreamWait::Nothing);
        Step::Go((room, slot))
    }

    /// The next batch in its wire form and the cursor past it, read from
    /// `read_from` up to the applied bound `until`; `None` once the client
    /// has been told the read failed.
    async fn read(
        &self,
        read_from: u64,
        until: u64,
        room: usize,
    ) -> Option<(ChangeBatch, ChangeCursor)> {
        let engine = Arc::clone(&self.engine);
        let dirs = Arc::clone(&self.oplog_dirs);
        let cursor = self.cursor.clone();
        let follower = self.follower.clone();
        let read_bytes = self.tuning.buffer_bytes as u64;
        let read = tokio::task::spawn_blocking(move || {
            read_encoded(&engine, &dirs, &cursor, &follower, read_bytes, until, room)
        })
        .await;
        let read = match read {
            Ok(read) => read,
            Err(e) => {
                self.delivery
                    .fail(Status::internal(format!("change stream read: {e}")))
                    .await;
                return None;
            }
        };
        match read {
            Ok(read) => Some(read),
            Err(e) => {
                self.delivery.fail(read_status(e, read_from)).await;
                None
            }
        }
    }

    /// Send a batch that moved the cursor; `false` when the stream ends.
    ///
    /// The batch is disclosed only while its principal may still read the
    /// namespace, as the catalog holds now.
    async fn deliver(
        &self,
        batch: ChangeBatch,
        slot: OwnedSemaphorePermit,
        entries: u64,
        more: bool,
    ) -> bool {
        if self.reader.is_some() {
            let (engine, reader) = (Arc::clone(&self.engine), self.reader.clone());
            let admitted =
                tokio::task::spawn_blocking(move || admit_reader(&engine, reader.as_ref()))
                    .await
                    .unwrap_or_else(|e| Err(Status::internal(format!("access check: {e}"))));
            if let Err(status) = admitted {
                self.delivery.fail(status).await;
                return false;
            }
        }
        let delivers = Delivers {
            stream: Arc::clone(self.live.stream()),
            position: self.cursor.position(),
            inside_unit: !self.cursor.at_unit_start(),
        };
        self.delivery
            .send(batch, slot, entries, more, Some(delivers))
            .await
            .is_ok()
    }

    /// Sleep until an entry applies, a write to the registration applies, or
    /// the client leaves; `false` when the client left. A stream reads: it
    /// writes nothing to the registry or the log while it waits.
    async fn wait_applied(&mut self) -> bool {
        self.live.stream().waits(ChangeStreamWait::Applied);
        match self.applied_changes.as_mut() {
            Some(changes) => tokio::select! {
                changed = changes.changed() => {
                    if changed.is_err() {
                        // The node is gone; nothing more applies.
                        self.applied_changes = None;
                    }
                }
                () = Registration::changed(&mut self.registration) => {}
                () = self.delivery.closed() => return false,
            },
            None => tokio::select! {
                () = Registration::changed(&mut self.registration) => {}
                () = self.delivery.closed() => return false,
            },
        }
        true
    }
}

/// One read of the log for a stream, run off the runtime: the batch in its
/// wire form and the cursor past it.
///
/// What one read holds, its batch, the label names it needs and the batch's
/// wire form together, is `read_bytes`: a unit larger than this goes out in
/// fragments, the cursor continuing inside it. The log's entries are decoded
/// once for every stream and shared.
fn read_encoded(
    engine: &StorageEngine,
    dirs: &[PathBuf],
    cursor: &ChangeCursor,
    follower: &coordinode_storage::engine::decoded_log::ChangeFollower,
    read_bytes: u64,
    until: u64,
    room: usize,
) -> Result<(ChangeBatch, ChangeCursor), StorageError> {
    let budget = QueryBudget::new(read_bytes);
    let mut names = ReadNames::default();
    let mut form = ProtoForm::new(engine, &mut names, cursor);
    let read = engine.read_changes_log_encoded(
        cursor,
        dirs,
        until,
        room,
        &budget,
        &mut form,
        Some(follower),
    );
    // A name that could not be read stopped the read: its cause is the
    // read's, whatever the read made of the stop.
    if let Some(failed) = form.failed.take() {
        return Err(failed);
    }
    let (batch, charge) = read?;
    let proto = batch_to_proto(&batch, &names)?;
    // The wire form goes on alone, in the stream's slot.
    let cursor = batch.cursor.clone();
    drop((batch, names));
    drop(charge);
    Ok((proto, cursor))
}

/// One open change stream in `coordinode_subscription_active`, labelled by
/// how its batches are delivered; released when the stream's task ends.
struct OpenStream(&'static str);

impl OpenStream {
    fn count(delivery: &Delivery) -> Self {
        let transport = match delivery {
            Delivery::Stream { .. } => "stream",
            Delivery::Session { .. } => "session",
        };
        metrics::gauge!("coordinode_subscription_active", "transport" => transport).increment(1.0);
        Self(transport)
    }
}

impl Drop for OpenStream {
    fn drop(&mut self) {
        metrics::gauge!("coordinode_subscription_active", "transport" => self.0).decrement(1.0);
    }
}

/// The label names one read needs, each identity looked up once and kept
/// for that read only, its room taken from the read before it is kept: the
/// read's wire form takes its names from here, and they go with the read.
#[derive(Default)]
struct ReadNames {
    /// The name each label was created under, by identity.
    names: Vec<(LabelId, String)>,
    /// The catalog snapshot the read names its labels at, pinned for the
    /// read: taken at its first lookup.
    snapshot: Option<(u64, coordinode_storage::engine::coordinator::SnapshotPin)>,
}

/// What one catalog lookup found, inside the read of the identity record.
enum Found {
    Name(String),
    Refused,
    Missing,
    Unreadable(core::str::Utf8Error),
}

impl ReadNames {
    /// The name `label` was created under, looked up in the catalog the
    /// first time this read needs it; `None` when `take` refuses the room to
    /// keep it. The name is copied out of the record read only after its
    /// room is taken.
    fn resolve(
        &mut self,
        engine: &StorageEngine,
        label: LabelId,
        take: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Option<&str>, StorageError> {
        let at = match self.names.binary_search_by_key(&label, |(id, _)| *id) {
            Ok(at) => return Ok(Some(self.names[at].1.as_str())),
            Err(at) => at,
        };
        if self.names.len() == self.names.capacity() {
            let slot = core::mem::size_of::<(LabelId, String)>();
            let grown = self.names.capacity().max(2) * 2;
            if !take((grown * slot) as u64) {
                return Ok(None);
            }
            self.names.reserve_exact(grown - self.names.len());
        }
        // Every label an applied unit carries had its identity record
        // written before that unit, and the record never changes: the
        // current seqno holds it, whether or not an independent earlier
        // write is still landing. Only this immutable map is read here.
        let seqno = self.snapshot.get_or_insert_with(|| engine.pin_snapshot()).0;
        let key = coordinode_core::schema::label_id::label_id_key(label);
        let found = engine.with_snapshot_value(
            &seqno,
            coordinode_storage::engine::partition::Partition::Schema,
            &key,
            |record| match record {
                None => Found::Missing,
                Some(record) => match core::str::from_utf8(record) {
                    Err(e) => Found::Unreadable(e),
                    Ok(_) if !take(record.len() as u64) => Found::Refused,
                    Ok(name) => Found::Name(name.to_owned()),
                },
            },
        )?;
        let name = match found {
            Found::Name(name) => name,
            Found::Refused => return Ok(None),
            Found::Missing => {
                return Err(StorageError::Serialization(format!(
                    "label {label} has no identity record"
                )));
            }
            Found::Unreadable(e) => {
                return Err(StorageError::Serialization(format!(
                    "the name of label {label}: {e}"
                )));
            }
        };
        self.names.insert(at, (label, name));
        Ok(Some(self.names[at].1.as_str()))
    }

    /// `label` on the wire: its identity and the name this read resolved.
    fn label(&self, label: LabelId) -> Result<Label, StorageError> {
        let at = self
            .names
            .binary_search_by_key(&label, |(id, _)| *id)
            .map_err(|_| {
                StorageError::Serialization(format!("label {label} was not resolved by the read"))
            })?;
        Ok(Label {
            id: label.get(),
            name: self.names[at].1.clone(),
        })
    }

    fn labels(&self, labels: &[LabelId]) -> Result<Vec<Label>, StorageError> {
        let mut out = Vec::with_capacity(labels.len());
        for &label in labels {
            out.push(self.label(label)?);
        }
        Ok(out)
    }
}

/// What the wire form of a batch takes, unit by unit and event by event,
/// charged to the read with the events it is built from.
struct ProtoForm<'a> {
    engine: &'a StorageEngine,
    names: &'a mut ReadNames,
    /// The batch's cursor, charged with its first unit.
    cursor: u64,
    /// Why a label's name could not be read: the read stops there and
    /// fails with it.
    failed: Option<StorageError>,
}

impl<'a> ProtoForm<'a> {
    fn new(engine: &'a StorageEngine, names: &'a mut ReadNames, cursor: &ChangeCursor) -> Self {
        Self {
            engine,
            names,
            failed: None,
            // The batch's cursor encodes as this one does; twice its length
            // covers the room its encoding grows into.
            cursor: 2 * cursor.to_bytes().len() as u64,
        }
    }
}

impl feed::ChangeEncoding for ProtoForm<'_> {
    fn unit(&mut self) -> u64 {
        core::mem::size_of::<ChangeUnit>() as u64 + core::mem::take(&mut self.cursor)
    }

    fn event(
        &mut self,
        event: &feed::LogicalEvent<'_>,
        take: &mut dyn FnMut(u64) -> bool,
    ) -> Option<u64> {
        let (engine, names) = (self.engine, &mut *self.names);
        let (target, label) = match &event.target {
            feed::Target::Node(_) => (0, None),
            feed::Target::Relationship { edge_type, .. } => (edge_type.len() as u64, None),
            // A relationship's type and instance, or an owner's key: no more
            // than the key holds.
            feed::Target::RelationshipProperties(key)
            | feed::Target::RelationshipInstance(key)
            | feed::Target::BlobOwner(key) => (key.len() as u64, None),
            feed::Target::Scope { label, .. } | feed::Target::Label(label) => (0, Some(*label)),
        };
        let routing = event
            .routing
            .iter()
            .flat_map(|routing| routing.before.iter().chain(routing.after.iter()));
        let mut bytes = core::mem::size_of::<LogicalChange>() as u64
            + event.payload.map_or(0, |payload| payload.len() as u64)
            + target;
        for &label in label.iter().chain(routing) {
            let name = match names.resolve(engine, label, take) {
                Ok(Some(name)) => name.len(),
                Ok(None) => return None,
                // The read stops here and fails with the cause.
                Err(e) => {
                    self.failed = Some(e);
                    return None;
                }
            };
            bytes += (core::mem::size_of::<Label>() + name) as u64;
        }
        Some(bytes)
    }
}

/// The batch a client receives for `batch`, its labels named as the read
/// resolved them.
fn batch_to_proto(
    batch: &feed::ChangeBatch,
    names: &ReadNames,
) -> Result<ChangeBatch, StorageError> {
    let mut units = Vec::with_capacity(batch.units.len());
    for unit in &batch.units {
        let mut events = Vec::with_capacity(unit.events.len());
        for event in &unit.events {
            events.push(event_to_proto(event, names)?);
        }
        units.push(ChangeUnit {
            commit_ts: unit.commit_ts,
            log_index: unit.position.index,
            unit: unit.position.sub,
            projected: unit.projected,
            events,
            first_ordinal: unit.first,
            end_ordinal: unit.through,
        });
    }
    Ok(ChangeBatch {
        units,
        cursor: batch.cursor.to_bytes(),
    })
}

fn event_to_proto(
    event: &feed::ChangeEvent,
    names: &ReadNames,
) -> Result<LogicalChange, StorageError> {
    let malformed = |what: &str| StorageError::Serialization(format!("a change event's {what}"));
    let relationship = |key: &[u8]| -> Result<RelationshipTarget, StorageError> {
        let parts = feed::edgeprop_parts(key).ok_or_else(|| malformed("edge property key"))?;
        Ok(RelationshipTarget {
            edge_type: String::from_utf8_lossy(parts.edge_type).into_owned(),
            source_id: parts.source,
            target_id: parts.target,
            instance: parts.instance.map(<[u8]>::to_vec).unwrap_or_default(),
        })
    };
    let target = match &event.target {
        OwnedTarget::Node(key) => {
            let node = if let Some((_, id)) = coordinode_core::graph::node::decode_node_key(key) {
                NodeTarget {
                    node_id: id.as_raw(),
                    valid_from: None,
                }
            } else {
                let (_, id, valid_from) =
                    coordinode_core::graph::node::decode_temporal_node_key(key)
                        .ok_or_else(|| malformed("node key"))?;
                NodeTarget {
                    node_id: id.as_raw(),
                    valid_from: Some(valid_from),
                }
            };
            logical_change::Target::Node(node)
        }
        OwnedTarget::Relationship {
            edge_type,
            source,
            target,
        } => logical_change::Target::Relationship(RelationshipTarget {
            edge_type: String::from_utf8_lossy(edge_type).into_owned(),
            source_id: *source,
            target_id: *target,
            instance: Vec::new(),
        }),
        OwnedTarget::RelationshipProperties(key) => {
            logical_change::Target::Properties(relationship(key)?)
        }
        OwnedTarget::RelationshipInstance(key) => {
            logical_change::Target::Instance(relationship(key)?)
        }
        OwnedTarget::Scope { label, activation } => logical_change::Target::Scope(ScopeTarget {
            label: Some(names.label(*label)?),
            activation: *activation,
        }),
        OwnedTarget::BlobOwner(key) => logical_change::Target::BlobOwner(key.clone()),
        OwnedTarget::Label(label) => logical_change::Target::DroppedLabel(names.label(*label)?),
    };
    let (labels_before, labels_after) = match &event.labels {
        Some((before, after)) => (names.labels(before)?, names.labels(after)?),
        None => (Vec::new(), Vec::new()),
    };
    Ok(LogicalChange {
        ordinal: event.id.ordinal,
        action: match event.action {
            feed::Action::Put => ChangeAction::Put,
            feed::Action::Patch => ChangeAction::Patch,
            feed::Action::Remove => ChangeAction::Remove,
            feed::Action::ScopeChange => ChangeAction::ScopeChange,
            feed::Action::Drop => ChangeAction::Drop,
        } as i32,
        target: Some(target),
        payload: event.payload.clone().unwrap_or_default(),
        delivery: match event.delivery {
            feed::Delivery::Apply | feed::Delivery::None => ChangeDelivery::Apply,
            feed::Delivery::Enter => ChangeDelivery::Enter,
            feed::Delivery::Leave => ChangeDelivery::Leave,
        } as i32,
        labels_before,
        labels_after,
    })
}

mod delivery;
mod live;
use delivery::Delivers;
pub(crate) use delivery::{Credit, Delivery, Outgoing, SessionEnd, Subscriptions, session_error};
use live::{LiveGuard, LiveStreamInfo, LiveStreams};

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
