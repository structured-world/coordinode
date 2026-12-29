//! # CoordiNode Rust Client
//!
//! Official Rust client for CoordiNode over native gRPC. It links no database
//! engine and covers the application surface:
//!
//! - queries with parameters and causal reads ([`CoordinodeClient::execute_cypher`],
//!   [`CoordinodeClient::execute_causal_read`]);
//! - interactive transactions with rows before the decision, conditional
//!   commits and explicit rollback ([`CoordinodeClient::begin`], [`transaction`]);
//! - operation identity: writes that take effect at most once, resolved after
//!   a lost answer on any connection ([`operation`],
//!   [`CoordinodeClient::resolve_operation`]);
//! - schema publication and readiness ([`schema`],
//!   [`CoordinodeClient::publish_schema`]);
//! - change streams ([`CoordinodeClient::subscribe`]);
//! - typed refusals ([`ServerError`], [`Reason`]).
//!
//! ## Quick start
//!
//! ```no_run
//! # tokio_test::block_on(async {
//! use coordinode_client::CoordinodeClient;
//!
//! // A server serves tenant data to a client that names its namespace.
//! let mut client = CoordinodeClient::builder("http://localhost:7080")
//!     .namespace("default")
//!     .build()
//!     .await
//!     .unwrap();
//!
//! let rows = client.execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 5")
//!     .await
//!     .unwrap();
//!
//! for row in rows {
//!     println!("{:?}", row);
//! }
//! # })
//! ```
//!
//! ## Source location tracking
//!
//! Enable `debug_source_tracking` in development to let the server's Query
//! Advisor map slow-query suggestions to exact call sites in your application:
//!
//! ```no_run
//! # tokio_test::block_on(async {
//! use coordinode_client::CoordinodeClient;
//!
//! let mut client = CoordinodeClient::builder("http://localhost:7080")
//!     .namespace("default")          // ← the namespace every call works in
//!     .debug_source_tracking(true)   // ← attach file:line to every query
//!     .app_name("my-service")
//!     .app_version(env!("CARGO_PKG_VERSION"))
//!     .build()
//!     .await
//!     .unwrap();
//!
//! // The statement carries its call site (file "src/api/handlers/feed.rs",
//! // line 47); the session names the application ("my-service") once.
//! let rows = client.execute_cypher("MATCH (u:User)-[:FOLLOWS]->(f) RETURN f LIMIT 10")
//!     .await
//!     .unwrap();
//! # })
//! ```
//!
//! ## Transport
//!
//! Statements travel over one persistent bidirectional session per client,
//! opened on first use: no connection, authentication or stream setup per
//! statement. Where a proxy cannot carry a bidirectional stream, choose one
//! unary call per statement with [`Transport::Unary`].
//!
//! ## Nearest reads
//!
//! A client given several members of a group
//! ([`CoordinodeClientBuilder::endpoints`]) measures how fast each answers
//! when it is built and sends a read a follower may serve to the fastest. A
//! member there whose view does not meet the read's causal bound passes it
//! once to a member that can, within the read's one wait, so the caller
//! makes one call either way:
//!
//! ```no_run
//! # tokio_test::block_on(async {
//! use std::collections::HashMap;
//! use coordinode_client::{CausalToken, CoordinodeClient, ReadPreference};
//!
//! let mut client = CoordinodeClient::builder("http://node1:7080")
//!     .namespace("default")
//!     .endpoints(["http://node2:7080", "http://node3:7080"])
//!     .build()
//!     .await
//!     .unwrap();
//! // Refresh a key after a change event committed at `seen`.
//! let seen = CausalToken::from(0);
//! let (rows, _) = client
//!     .execute_causal_read_with_preference(
//!         "MATCH (d:Doc {id: 1}) RETURN d",
//!         HashMap::new(),
//!         seen,
//!         ReadPreference::Nearest,
//!     )
//!     .await
//!     .unwrap();
//! # let _ = rows;
//! # })
//! ```
//!
//! Source tracking relies on Rust's built-in `#[track_caller]` attribute.
//! No macros are needed — simply call the normal client methods and the
//! driver infers the caller's `file:line` automatically.

pub mod config;
pub mod error;
pub mod operation;
mod routing;
pub mod schema;
mod session;
mod source;
pub mod subscription;
pub mod transaction;
mod transport;
mod value;

pub use config::{ClientConfig, ClientTls, CoordinodeClientBuilder, Transport};
pub use error::{ClientError, ConnectionError, Reason, ServerError};
pub use operation::{Issuer, IssuerState, OperationOutcome, OperationRef, OperationStore};
/// The MessagePack value type a [`Value::Document`] holds.
pub use rmpv;
pub use subscription::{
    ChangeAction, ChangeBatch, ChangeDelivery, ChangeEvent, ChangeTarget, ChangeUnit, Cursor,
    Relationship, Retention, SubscribeOptions, Subscription,
};
pub use transaction::{BeginOptions, CommitOptions, Committed, Expect, Transaction};
pub use value::{Path, PathRel, Value, record_version};

/// Causal consistency token: the latest operation time a causal session has
/// observed.
///
/// Returned by [`CoordinodeClient::execute_causal_write`] and
/// [`CoordinodeClient::execute_causal_read`], and passed to the next causal
/// read. It wraps an operation time: a write's commit timestamp, or, for a
/// read or a transaction that wrote nothing, the latest commit its view saw
/// that every member applying the same log can reach. That is a causal lower
/// bound for what follows: it covers the state read, need not be any write's
/// timestamp, and is not the moment the view was opened. A read bounded by it
/// is served only
/// where every commit at or below it is applied, on the leader or a follower
/// alike, which gives read-your-writes and monotonic reads. A session keeps
/// the largest token it has received; tokens order by time, so
/// `a.max(b)` combines two.
///
/// A member that does not meet the bound yet waits for it within the call,
/// or, for a client built with
/// [`CoordinodeClientBuilder::immediate_reads`], refuses the read at once
/// with `UNAVAILABLE`, reason `READ_NOT_READY`. The same holds standalone,
/// where the token is the write's commit timestamp, never zero.
///
/// [`CoordinodeClientBuilder::immediate_reads`]: config::CoordinodeClientBuilder::immediate_reads
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CausalToken(u64);

impl CausalToken {
    /// The operation time, in the server's HLC microseconds.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

impl From<u64> for CausalToken {
    fn from(operation_time: u64) -> Self {
        Self(operation_time)
    }
}

use std::collections::HashMap;
use std::future::Future;
use std::panic::Location;
use std::sync::Arc;

// Proto modules generated by build.rs from the proto/ submodule.
// Generated code has clippy warnings that are outside our control.
#[allow(clippy::all, dead_code)]
mod proto {
    pub mod common {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.common.rs"));
    }
    pub mod graph {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.graph.rs"));
    }
    // Replication types (ReadPreference, ReadConcern, WriteConcern).
    // Required because cypher.proto imports consistency.proto and the generated
    // query code resolves ReadConcern/ReadPreference via `super::replication::`.
    pub mod replication {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.replication.rs"));
    }
    pub mod query {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.query.rs"));
    }
    pub mod session {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.session.rs"));
    }
    pub mod operation {
        include!(concat!(env!("OUT_DIR"), "/coordinode.v1.operation.rs"));
    }
    // The v2 schema package names v1 types by their package path
    // (`super::super::v1::...`), which these re-exports resolve.
    pub mod v1 {
        pub use super::{common, operation, query, replication};
    }
    pub mod v2 {
        pub mod graph {
            include!(concat!(env!("OUT_DIR"), "/coordinode.v2.graph.rs"));
        }
    }
}

use proto::{
    graph::{GetNodeRequest, graph_service_client::GraphServiceClient},
    operation::{
        AcknowledgeOperationsRequest, EnrollIssuerRequest, ResolveOperationRequest,
        ResumeIssuerRequest, RetireOperationsRequest,
        operation_service_client::OperationServiceClient,
    },
    query::{ExecuteCypherRequest, cypher_service_client::CypherServiceClient},
    replication::{
        Journal, ReadConcern, ReadConcernLevel, Readiness, WriteConcern, WriteConcernMode,
    },
    session::{Execute, client_frame, server_frame},
};

/// Routing preference for read queries in a replicated cluster.
///
/// Mirrors the wire-level `ReadPreference`: [`Primary`] reads always
/// execute on the Raft leader (strongest freshness), the other
/// variants allow follower nodes to serve the read for scale-out.
/// Follower reads observe the follower's applied state; combine with
/// [`CoordinodeClient::execute_causal_read`] when read-your-writes is
/// required.
///
/// [`Primary`]: ReadPreference::Primary
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadPreference {
    /// Read from the Raft leader only (default). Fails on followers.
    #[default]
    Primary,
    /// Prefer the leader, fall back to this node when it is a follower.
    PrimaryPreferred,
    /// Read from a follower only. Fails on the leader.
    Secondary,
    /// Prefer a follower, also accept the leader.
    SecondaryPreferred,
    /// Read from whichever node serves the connection.
    Nearest,
}

impl ReadPreference {
    fn to_proto(self) -> i32 {
        use proto::replication::ReadPreference as Wire;
        match self {
            ReadPreference::Primary => Wire::Primary as i32,
            ReadPreference::PrimaryPreferred => Wire::PrimaryPreferred as i32,
            ReadPreference::Secondary => Wire::Secondary as i32,
            ReadPreference::SecondaryPreferred => Wire::SecondaryPreferred as i32,
            ReadPreference::Nearest => Wire::Nearest as i32,
        }
    }
}

/// A single result row: column name → property value.
pub type Row = HashMap<String, Value>;

/// CoordiNode gRPC client.
///
/// Create with [`CoordinodeClient::connect`] or [`CoordinodeClient::builder`].
/// All query methods are `#[track_caller]` — when `debug_source_tracking` is
/// enabled the caller's `file:line` is automatically sent to the server.
pub struct CoordinodeClient {
    config: ClientConfig,
    channel: transport::Connection,
    cypher: CypherServiceClient<transport::Connection>,
    /// The persistent session subscriptions ride, opened on first use.
    session: Option<Arc<session::SessionLink>>,
    /// The endpoints of the group this client reaches, fastest first, when
    /// it was given more than one.
    routes: Option<routing::Routes>,
    /// The client's causal session: the largest causal receipt it has
    /// received, from statements, commits, publications and resolved
    /// operations. Every later read and transaction of the client is bounded
    /// by it, whichever connection carries it. Shared with the client's open
    /// transactions, whose commits raise it.
    causal: Arc<core::sync::atomic::AtomicU64>,
}

impl CoordinodeClient {
    // ── Constructors ──────────────────────────────────────────────────────────

    /// Connect to `endpoint` with default settings (no source tracking).
    ///
    /// Equivalent to `CoordinodeClient::builder(endpoint).build().await`.
    pub async fn connect(endpoint: impl Into<String>) -> Result<Self, ClientError> {
        CoordinodeClientBuilder::new(endpoint).build().await
    }

    /// Return a builder to configure the client before connecting.
    pub fn builder(endpoint: impl Into<String>) -> CoordinodeClientBuilder {
        CoordinodeClientBuilder::new(endpoint)
    }

    /// Internal: connect using a fully-built [`ClientConfig`].
    pub(crate) async fn connect_with_config(config: ClientConfig) -> Result<Self, ClientError> {
        let channel = transport::Connection::connect(&config.endpoint, &config.security).await?;

        let cypher = CypherServiceClient::new(channel.clone());
        let routes = routing::Routes::probe(&config, &channel).await;

        Ok(Self {
            config,
            channel,
            cypher,
            session: None,
            routes,
            causal: Arc::default(),
        })
    }

    // ── Causal session ────────────────────────────────────────────────────────

    /// The client's causal bookmark: the largest causal receipt it has
    /// received. Every read and transaction this client runs is bounded by
    /// it on its own; hand it to another client
    /// ([`Self::advance_causal_bookmark`]) to carry a dependency between
    /// independent sessions. A bookmark of a session that only read carries
    /// the state it observed, never a later point a member cannot reach.
    pub fn causal_bookmark(&self) -> CausalToken {
        CausalToken(self.causal.load(core::sync::atomic::Ordering::Acquire))
    }

    /// Bound this client's later reads and transactions by `bookmark` too: a
    /// bookmark another client took after a write this one must see.
    pub fn advance_causal_bookmark(&self, bookmark: CausalToken) {
        self.observe(bookmark.as_u64());
    }

    /// Fold a received causal receipt into the client's session.
    fn observe(&self, operation_time: u64) {
        self.causal
            .fetch_max(operation_time, core::sync::atomic::Ordering::AcqRel);
    }

    /// The read concern a statement that names none runs under: none before
    /// the session has received a receipt, then a causal bound at it.
    fn session_read_concern(&self) -> Option<ReadConcern> {
        let after = self.causal.load(core::sync::atomic::Ordering::Acquire);
        (after > 0).then(|| ReadConcern {
            level: ReadConcernLevel::Majority as i32,
            after_ts: after,
            after_position: None,
            readiness: self.readiness() as i32,
            at_timestamp: 0,
        })
    }

    /// What a causal read does while its bound is not met where it is
    /// served: refuse at once for a client that asked to, else the
    /// session's setting, which waits.
    fn readiness(&self) -> Readiness {
        if self.config.immediate_reads {
            Readiness::Immediate
        } else {
            Readiness::Unspecified
        }
    }

    /// The endpoints this client reaches, fastest first, as it measured them
    /// when it was built; empty when it was given only the one endpoint.
    pub fn endpoints_by_latency(&self) -> Vec<String> {
        self.routes.as_ref().map_or_else(Vec::new, |routes| {
            routes
                .members()
                .iter()
                .map(|route| route.endpoint.clone())
                .collect()
        })
    }

    // ── Change streams ────────────────────────────────────────────────────────

    /// Open a change-stream subscription on the client's persistent session.
    ///
    /// An ordinary watch ([`SubscribeOptions::watch`]) is a read: it names
    /// only what it follows, registers nothing and owns nothing on the
    /// server. Save a batch's cursor with what you did with its units, and
    /// open again [`from`](SubscribeOptions::from) it to continue:
    ///
    /// ```no_run
    /// # tokio_test::block_on(async {
    /// use coordinode_client::{CoordinodeClient, SubscribeOptions};
    ///
    /// let mut client = CoordinodeClient::builder("http://localhost:7080")
    ///     .namespace("default")
    ///     .build()
    ///     .await
    ///     .unwrap();
    /// let mut watch = client
    ///     .subscribe(SubscribeOptions::watch().labels(["Order"]))
    ///     .await
    ///     .unwrap();
    /// // Where the watch starts, before any event: resuming from it misses
    /// // nothing committed after the open.
    /// let mut processed = watch.start().clone();
    /// while let Some(batch) = watch.next().await.unwrap() {
    ///     for unit in &batch.units {
    ///         println!("{} events at {}", unit.events.len(), unit.log_index);
    ///     }
    ///     // Saved together with the effects the units had.
    ///     processed = batch.cursor;
    /// }
    /// # let _ = processed;
    /// # })
    /// ```
    ///
    /// A named registration ([`SubscribeOptions::register`]) is an explicit
    /// choice for a consumer whose position the server keeps, with
    /// [`Subscription::acknowledge`], or whose history it protects
    /// ([`Retention::Strict`]).
    ///
    /// # Errors
    ///
    /// The session could not be opened, or the server refused the
    /// subscription (a cursor read with another interest, a position it no
    /// longer holds, an already live consumer id, an ended incarnation).
    pub async fn subscribe(
        &mut self,
        options: SubscribeOptions,
    ) -> Result<Subscription, ClientError> {
        Subscription::open(self.session().await?, &options).await
    }

    /// The persistent session, opened now if none is open.
    async fn session(&mut self) -> Result<Arc<session::SessionLink>, ClientError> {
        if let Some(link) = self.session.as_ref().filter(|link| !link.is_closed()) {
            return Ok(Arc::clone(link));
        }
        let link = session::SessionLink::open(self.channel.clone(), &self.config).await?;
        self.session = Some(Arc::clone(&link));
        Ok(link)
    }

    /// `message` as a request naming this client's namespace and carrying
    /// its credentials.
    fn request<T>(&self, message: T) -> tonic::Request<T> {
        let mut request = tonic::Request::new(message);
        self.config
            .attach_namespace_and_credentials(request.metadata_mut());
        request
    }

    // ── Interactive transactions ──────────────────────────────────────────────

    /// Open an interactive transaction on the client's session.
    ///
    /// ```no_run
    /// # tokio_test::block_on(async {
    /// use coordinode_client::{ClientTls, CommitOptions, CoordinodeClient, Expect};
    ///
    /// // A server serving principals: the client proves itself with its
    /// // certificate, works in its namespace, and owns the issuer it enrolls.
    /// let tls = ClientTls::from_ca_pem(&std::fs::read("ca.pem").unwrap())
    ///     .unwrap()
    ///     .with_identity_pem(
    ///         &std::fs::read("client.crt").unwrap(),
    ///         &std::fs::read("client.key").unwrap(),
    ///     )
    ///     .unwrap();
    /// let mut client = CoordinodeClient::builder("https://db.example:7080")
    ///     .namespace("ledger")
    ///     .tls(tls)
    ///     .build()
    ///     .await
    ///     .unwrap();
    /// let issuer = client.enroll_issuer(*b"my-service-id-01", None).await.unwrap();
    ///
    /// let version = client.node_version(42).await.unwrap().expect("the node exists");
    /// let mut tx = client.begin().await.unwrap();
    /// tx.execute("MATCH (s) WHERE id(s) = 42 SET s.level = 3").await.unwrap();
    /// let committed = tx
    ///     .commit(CommitOptions {
    ///         operation: Some(issuer.allocate().unwrap()),
    ///         expect: vec![Expect::version(42, version)],
    ///         ..CommitOptions::default()
    ///     })
    ///     .await
    ///     .unwrap();
    /// # let _ = committed;
    /// # })
    /// ```
    ///
    /// # Errors
    ///
    /// The session could not be opened, or the Begin could not be sent. A
    /// Begin the server refuses fails the first statement.
    pub async fn begin(&mut self) -> Result<Transaction, ClientError> {
        self.begin_with(BeginOptions::default()).await
    }

    /// [`Self::begin`] with options: the operation the transaction carries out.
    ///
    /// # Errors
    ///
    /// As [`Self::begin`].
    pub async fn begin_with(&mut self, options: BeginOptions) -> Result<Transaction, ClientError> {
        let link = self.session().await?;
        // An explicit bound, or the session's: a transaction reads every
        // write the client received a receipt for.
        let session = self.causal_bookmark();
        let options = BeginOptions {
            after: Some(options.after.map_or(session, |after| after.max(session)))
                .filter(|after| after.as_u64() > 0),
            ..options
        };
        Transaction::begin(
            link,
            options,
            transaction::Settings {
                statement_timeout_ms: self.config.statement_timeout_ms(),
                readiness: self.readiness(),
            },
            self.config.debug_source_tracking,
            Arc::clone(&self.causal),
        )
        .await
    }

    // ── Operation identity ────────────────────────────────────────────────────

    /// Enroll a new incarnation of the logical client `issuer` (16 bytes it
    /// keeps across restarts), closing every earlier one. `store`, when set,
    /// records the issuer's state before each allocation is used.
    ///
    /// # Errors
    ///
    /// The server refused the enrollment.
    pub async fn enroll_issuer(
        &mut self,
        issuer: [u8; 16],
        store: Option<Arc<dyn OperationStore>>,
    ) -> Result<Issuer, ClientError> {
        let response = OperationServiceClient::new(self.channel.clone())
            .enroll_issuer(self.request(EnrollIssuerRequest {
                issuer: issuer.to_vec(),
            }))
            .await?
            .into_inner();
        let state = IssuerState {
            issuer,
            incarnation: response.incarnation,
            next_sequence: response.next_sequence,
            deployment: operation::array16(&response.deployment)?,
        };
        if let Some(store) = &store {
            store.persist(&state).map_err(ClientError::Persistence)?;
        }
        Ok(Issuer::new(state, store))
    }

    /// Resume an incarnation after a restart from the state its store last
    /// recorded. The server continues past every number already retired.
    ///
    /// # Errors
    ///
    /// The incarnation is closed or unknown here (`FAILED_PRECONDITION`):
    /// enroll a new one, and resolve the old incarnation's unknown operations
    /// first.
    pub async fn resume_issuer(
        &mut self,
        state: IssuerState,
        store: Option<Arc<dyn OperationStore>>,
    ) -> Result<Issuer, ClientError> {
        let response = OperationServiceClient::new(self.channel.clone())
            .resume_issuer(self.request(ResumeIssuerRequest {
                issuer: state.issuer.to_vec(),
                incarnation: state.incarnation,
                next_sequence: state.next_sequence,
            }))
            .await?
            .into_inner();
        let state = IssuerState {
            next_sequence: response.next_sequence,
            deployment: operation::array16(&response.deployment)?,
            ..state
        };
        if let Some(store) = &store {
            store.persist(&state).map_err(ClientError::Persistence)?;
        }
        Ok(Issuer::new(state, store))
    }

    /// How `operation` stands. With `exclude`, an operation nothing is
    /// recorded of is first excluded through the log, so the answer is final:
    /// [`OperationOutcome::Committed`] or [`OperationOutcome::Aborted`]. The
    /// proof a client needs before running the work again under a new
    /// reference. Without it, the serving member reports what it applied.
    ///
    /// # Errors
    ///
    /// The server refused (`NOT_LEADER` for `exclude` off the leader).
    pub async fn resolve_operation(
        &mut self,
        operation: &OperationRef,
        exclude: bool,
    ) -> Result<OperationOutcome, ClientError> {
        let response = OperationServiceClient::new(self.channel.clone())
            .resolve_operation(self.request(ResolveOperationRequest {
                operation: Some(operation.to_proto()),
                exclude,
            }))
            .await?
            .into_inner();
        let outcome = OperationOutcome::from_proto(&response);
        if let OperationOutcome::Committed { commit_ts } = outcome {
            // A resolved commit is a write the session depends on now.
            self.observe(commit_ts);
        }
        Ok(outcome)
    }

    /// Release the outcomes of `sequences` of `issuer`'s incarnation, which
    /// the caller no longer needs: each settled one then reads as retired. An
    /// operation still owed its outcome is left as it is.
    ///
    /// # Errors
    ///
    /// The server refused.
    pub async fn acknowledge_operations(
        &mut self,
        issuer: &IssuerState,
        sequences: &[u64],
    ) -> Result<(), ClientError> {
        OperationServiceClient::new(self.channel.clone())
            .acknowledge_operations(self.request(AcknowledgeOperationsRequest {
                issuer: issuer.issuer.to_vec(),
                incarnation: issuer.incarnation,
                sequences: sequences.to_vec(),
                deployment: issuer.deployment.to_vec(),
            }))
            .await?;
        Ok(())
    }

    /// Retire `issuer`'s numbers below `below`, up to the first one still
    /// owed its outcome; retired numbers admit nothing again.
    ///
    /// # Errors
    ///
    /// The server refused.
    pub async fn retire_operations(
        &mut self,
        issuer: &IssuerState,
        below: u64,
    ) -> Result<(), ClientError> {
        OperationServiceClient::new(self.channel.clone())
            .retire_operations(self.request(RetireOperationsRequest {
                issuer: issuer.issuer.to_vec(),
                incarnation: issuer.incarnation,
                below,
                deployment: issuer.deployment.to_vec(),
            }))
            .await?;
        Ok(())
    }

    /// Run an autonomous write as `operation`: it takes effect at most once
    /// however it is retried, on this connection or another.
    ///
    /// ```no_run
    /// # tokio_test::block_on(async {
    /// # use std::collections::HashMap;
    /// use coordinode_client::{ClientError, ClientTls, CoordinodeClient};
    ///
    /// // A server serving principals: the client authenticates with the API
    /// // key the deployment issued it, over TLS, in its namespace.
    /// let tls = ClientTls::from_ca_pem(&std::fs::read("ca.pem").unwrap()).unwrap();
    /// let mut client = CoordinodeClient::builder("https://db.example:7080")
    ///     .namespace("ledger")
    ///     .tls(tls)
    ///     .api_key(std::env::var("COORDINODE_API_KEY").unwrap())
    ///     .build()
    ///     .await
    ///     .unwrap();
    /// let issuer = client.enroll_issuer(*b"my-service-id-01", None).await.unwrap();
    /// let op = issuer.allocate().unwrap();
    /// match client.execute_operation("CREATE (:Event {kind: 'tick'})", HashMap::new(), op).await {
    ///     Ok((_rows, token)) => println!("committed at {}", token.as_u64()),
    ///     Err(ClientError::OutcomeUnknown { operation, .. }) => {
    ///         let outcome = client.resolve_operation(&operation, true).await.unwrap();
    ///         println!("{outcome:?}");
    ///     }
    ///     Err(e) => panic!("{e}"),
    /// }
    /// # })
    /// ```
    ///
    /// # Errors
    ///
    /// A refusal ([`ClientError::Server`]); [`ClientError::OperationSettled`]
    /// for an operation that settled already; [`ClientError::OutcomeUnknown`]
    /// when the answer was lost after the write left the client.
    #[track_caller]
    pub fn execute_operation(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
        operation: OperationRef,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        let query = query.into();
        async move {
            let (rows, operation_time) = self
                .execute_bound(query, params, Some(operation), location)
                .await?;
            self.observe(operation_time);
            Ok((rows, CausalToken(operation_time)))
        }
    }

    // ── Nodes and schema ──────────────────────────────────────────────────────

    /// The version node `node_id` is at: the commit timestamp of the write
    /// that produced its current state, the value [`Expect::version`] names.
    /// `None` when the node does not exist.
    ///
    /// # Errors
    ///
    /// The server refused; `FAILED_PRECONDITION`, reason
    /// `REVISION_UNAVAILABLE`, for a node whose original commit is unknown.
    pub async fn node_version(&mut self, node_id: u64) -> Result<Option<u64>, ClientError> {
        let answer = GraphServiceClient::new(self.channel.clone())
            .get_node(self.request(GetNodeRequest { node_id }))
            .await;
        match answer {
            Ok(node) => Ok(Some(node.into_inner().version)),
            Err(status) if status.code() == tonic::Code::NotFound => Ok(None),
            Err(status) => Err(status.into()),
        }
    }

    /// Publish label definitions, edge types and constraints together, in
    /// one catalog change or none. An absent object is created, an equal one
    /// kept.
    ///
    /// The call answers once the publication committed, with each object's
    /// readiness ([`schema::Publication::is_ready`]). Background work still
    /// running goes on without the call; [`schema::SchemaPackage::ready_wait`]
    /// waits that long at most for it, within the call. The answer's receipt
    /// joins the client's causal session, so a transaction begun after a
    /// ready publication sees its objects in force.
    ///
    /// # Errors
    ///
    /// Refused with nothing published: [`Reason::CatalogObjectDiffers`],
    /// [`Reason::CatalogRevisionMismatch`], an invalid declaration;
    /// [`ClientError::SchemaFailed`] when background work ended without
    /// putting an object in force (the publication stands, every other object
    /// as reported); [`ClientError::OperationSettled`] /
    /// [`ClientError::OutcomeUnknown`] for a publication carrying an
    /// operation.
    pub async fn publish_schema(
        &mut self,
        package: schema::SchemaPackage,
    ) -> Result<schema::Publication, ClientError> {
        let operation = package.operation;
        let request = package.into_proto();
        let answer = schema::client(self.channel.clone())
            .publish_schema(self.request(request))
            .await;
        let publication = match answer {
            Ok(response) => schema::Publication::from_proto(response.into_inner()),
            Err(status) => return Err(classify_unary(operation, status.into())),
        };
        self.observe(publication.receipt.as_u64());
        if publication.failed().next().is_some() {
            return Err(ClientError::SchemaFailed {
                publication: Box::new(publication),
            });
        }
        Ok(publication)
    }

    /// Wait up to `wait` for the background work `operations` names (from
    /// [`schema::PublishedObject::operation`]) to put its objects in force:
    /// the administrative way to follow work a publication left running,
    /// from any connection. Waiting, or giving up, cancels nothing.
    ///
    /// # Errors
    ///
    /// The server refused.
    pub async fn await_schema(
        &mut self,
        operations: &[u64],
        wait: std::time::Duration,
    ) -> Result<Vec<schema::Readiness>, ClientError> {
        let request = schema::await_request(operations, wait);
        let response = schema::client(self.channel.clone())
            .await_schema(self.request(request))
            .await?
            .into_inner();
        Ok(response
            .operations
            .into_iter()
            .map(schema::Readiness::from_proto)
            .collect())
    }

    // ── Cypher ────────────────────────────────────────────────────────────────

    /// Execute a Cypher query with no parameters.
    ///
    /// When `debug_source_tracking` is enabled, the caller's source location
    /// is attached to the request automatically via `#[track_caller]`.
    ///
    /// # Note on `#[track_caller]` and async
    ///
    /// Rust does not yet stabilise `#[track_caller]` on `async fn` (rust-lang/rust#110011).
    /// This method is therefore a synchronous `#[track_caller]` wrapper that captures
    /// `Location::caller()` before delegating to the async implementation. From the
    /// caller's perspective the API is unchanged: `client.execute_cypher(...).await`.
    #[track_caller]
    pub fn execute_cypher(
        &mut self,
        query: impl Into<String>,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        // Location is captured HERE — in the synchronous, #[track_caller] wrapper —
        // so it points to the user's call site, not to driver internals.
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_cypher_inner(query.into(), HashMap::new(), location)
    }

    /// Execute a Cypher query with named parameters.
    ///
    /// ```no_run
    /// # tokio_test::block_on(async {
    /// # use std::collections::HashMap;
    /// # use coordinode_client::{CoordinodeClient, Value};
    /// # let mut client = CoordinodeClient::builder("http://localhost:7080")
    /// #     .namespace("default")
    /// #     .build()
    /// #     .await
    /// #     .unwrap();
    /// let mut params = HashMap::new();
    /// params.insert("id".to_string(), Value::Int(42));
    ///
    /// let rows = client.execute_cypher_with_params(
    ///     "MATCH (u:User {id: $id}) RETURN u.name",
    ///     params,
    /// ).await.unwrap();
    /// # })
    /// ```
    #[track_caller]
    pub fn execute_cypher_with_params(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_cypher_inner(query.into(), params, location)
    }

    /// Execute a read query with an explicit [`ReadPreference`].
    ///
    /// [`execute_cypher`] and [`execute_cypher_with_params`] leave the
    /// preference to the server's configured default (the Raft leader unless
    /// the server says otherwise); this method names one, letting a
    /// connection to a follower serve reads ([`ReadPreference::Secondary`] /
    /// [`SecondaryPreferred`] / [`Nearest`]) for read scale-out.
    /// Follower reads observe that follower's applied state — use
    /// [`execute_causal_read`] when the read must observe a specific
    /// prior write.
    ///
    /// [`execute_cypher`]: CoordinodeClient::execute_cypher
    /// [`execute_cypher_with_params`]: CoordinodeClient::execute_cypher_with_params
    /// [`execute_causal_read`]: CoordinodeClient::execute_causal_read
    /// [`SecondaryPreferred`]: ReadPreference::SecondaryPreferred
    /// [`Nearest`]: ReadPreference::Nearest
    #[track_caller]
    pub fn execute_cypher_with_read_preference(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
        read_preference: ReadPreference,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        let query = query.into();
        async move {
            let (rows, _applied_index) = self
                .execute_request(query, params, Some(read_preference), None, None, location)
                .await?;
            Ok(rows)
        }
    }

    // ── Causal consistency ────────────────────────────────────────────────────

    /// Execute a write with **majority durability**, returning a causal token.
    ///
    /// The write is acknowledged only after a quorum of replicas holds it
    /// journaled. The returned [`CausalToken`] is its commit timestamp; pass
    /// it to [`execute_causal_read`] for read-your-writes, even when the read
    /// is served by a follower.
    ///
    /// # Errors
    ///
    /// [`ClientError::Server`] when the server refuses the write.
    ///
    /// [`execute_causal_read`]: CoordinodeClient::execute_causal_read
    #[track_caller]
    pub fn execute_causal_write(
        &mut self,
        query: impl Into<String>,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_causal_write_inner(query.into(), HashMap::new(), location)
    }

    /// Execute a write with **majority durability** and named parameters.
    ///
    /// Identical to [`execute_causal_write`] but accepts query parameters.
    ///
    /// [`execute_causal_write`]: CoordinodeClient::execute_causal_write
    #[track_caller]
    pub fn execute_causal_write_with_params(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_causal_write_inner(query.into(), params, location)
    }

    /// Execute a read that observes everything up to `after`, and return the
    /// session's token after it.
    ///
    /// The read is served only where every commit at or below `after` is
    /// applied, which gives **read-your-writes** for a token from
    /// [`execute_causal_write`] and **monotonic reads** for one from an
    /// earlier causal read. The returned token is the larger of `after` and
    /// the time this read was taken at: pass it to the next causal read.
    ///
    /// # Errors
    ///
    /// [`ClientError::Server`] with `UNAVAILABLE`, reason [`Reason::ReadNotReady`], when
    /// the serving member does not meet `after` yet and the client refuses
    /// at once (see [`CoordinodeClientBuilder::immediate_reads`]); with
    /// `DEADLINE_EXCEEDED` when the call's deadline ends the wait; any other
    /// refusal of the server.
    ///
    /// [`execute_causal_write`]: CoordinodeClient::execute_causal_write
    /// [`CoordinodeClientBuilder::immediate_reads`]: config::CoordinodeClientBuilder::immediate_reads
    #[track_caller]
    pub fn execute_causal_read(
        &mut self,
        query: impl Into<String>,
        after: CausalToken,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_causal_read_inner(query.into(), HashMap::new(), after, None, location)
    }

    /// Execute a causal read with named parameters.
    ///
    /// Identical to [`execute_causal_read`] but accepts query parameters.
    ///
    /// [`execute_causal_read`]: CoordinodeClient::execute_causal_read
    #[track_caller]
    pub fn execute_causal_read_with_params(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
        after: CausalToken,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_causal_read_inner(query.into(), params, after, None, location)
    }

    /// A causal read that names its [`ReadPreference`]: a refresh after a
    /// change event, for example, read where `preference` permits at or
    /// after `after`. A preference that lets a follower serve it goes to the
    /// fastest endpoint this client reaches
    /// ([`CoordinodeClientBuilder::endpoints`]); a member there that is
    /// behind `after` passes it once to a member that can serve it, within
    /// the one wait the client allows, so the caller makes one call either
    /// way. Any later update or deletion is what such a read sees.
    ///
    /// # Errors
    ///
    /// As [`Self::execute_causal_read`].
    ///
    /// [`CoordinodeClientBuilder::endpoints`]: config::CoordinodeClientBuilder::endpoints
    #[track_caller]
    pub fn execute_causal_read_with_preference(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
        after: CausalToken,
        preference: ReadPreference,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        self.execute_causal_read_inner(query.into(), params, after, Some(preference), location)
    }

    /// A **linearizable** read on the leader: it sees every write any client
    /// had committed, its commit answered as successful, before the read
    /// began, with no token to carry. A write acknowledged earlier than its
    /// commit (a weaker write concern) is not promised. Use it for
    /// a baseline a change stream continues: opened first, the stream's start
    /// is covered by what this read sees. Returns the read's causal token,
    /// which joins the client's session as every receipt does.
    ///
    /// # Errors
    ///
    /// [`ClientError::Server`] when no member leads or the leader cannot prove
    /// it still does within the call; any other refusal of the server.
    #[track_caller]
    pub fn execute_linearizable_read(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
    ) -> impl Future<Output = Result<(Vec<Row>, CausalToken), ClientError>> + '_ {
        let location = if self.config.debug_source_tracking {
            Some(Location::caller())
        } else {
            None
        };
        let query = query.into();
        async move {
            let read_concern = Some(ReadConcern {
                level: ReadConcernLevel::Linearizable as i32,
                after_ts: 0,
                after_position: None,
                readiness: self.readiness() as i32,
                at_timestamp: 0,
            });
            let (rows, operation_time) = self
                .execute_request(
                    query,
                    params,
                    Some(ReadPreference::Primary),
                    read_concern,
                    None,
                    location,
                )
                .await?;
            Ok((rows, CausalToken(operation_time)))
        }
    }

    // ── Config access ─────────────────────────────────────────────────────────

    /// Returns `true` when source location tracking is enabled.
    pub fn source_tracking_enabled(&self) -> bool {
        self.config.debug_source_tracking
    }

    // ── Internals ─────────────────────────────────────────────────────────────

    async fn execute_cypher_inner(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        location: Option<&'static Location<'static>>,
    ) -> Result<Vec<Row>, ClientError> {
        // Settings left unset: the server applies its configured defaults.
        let (rows, _applied_index) = self
            .execute_request(query, params, None, None, None, location)
            .await?;
        Ok(rows)
    }

    async fn execute_causal_write_inner(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, CausalToken), ClientError> {
        // Named explicitly rather than left to the server default: a causal
        // write's position is only a promise when a majority holds it journaled.
        let write_concern = Some(WriteConcern {
            w: Some(proto::replication::write_concern::W::Mode(
                WriteConcernMode::Majority as i32,
            )),
            journal: Journal::Journal as i32,
            timeout_ms: 0,
        });
        let (rows, operation_time) = self
            .execute_request(query, params, None, None, write_concern, location)
            .await?;
        Ok((rows, CausalToken(operation_time)))
    }

    async fn execute_causal_read_inner(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        after: CausalToken,
        preference: Option<ReadPreference>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, CausalToken), ClientError> {
        let read_concern = Some(ReadConcern {
            level: ReadConcernLevel::Majority as i32,
            after_ts: after.as_u64(),
            after_position: None,
            readiness: self.readiness() as i32,
            at_timestamp: 0,
        });
        let (rows, operation_time) = self
            .execute_request(query, params, preference, read_concern, None, location)
            .await?;
        Ok((rows, after.max(CausalToken(operation_time))))
    }

    /// Run an autonomous statement in the client's causal session: one that
    /// names no read concern reads at the session's bound, one that names a
    /// causal bound reads at the larger of the two, and the statement's
    /// receipt joins the session.
    async fn execute_request(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        preference: Option<ReadPreference>,
        read_concern: Option<ReadConcern>,
        write_concern: Option<WriteConcern>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, u64), ClientError> {
        let session = self.causal.load(core::sync::atomic::Ordering::Acquire);
        let read_concern = match read_concern {
            None => self.session_read_concern(),
            Some(mut named) => {
                if named.after_ts > 0 {
                    named.after_ts = named.after_ts.max(session);
                }
                Some(named)
            }
        };
        let statement_timeout_ms = self.config.statement_timeout_ms();
        let (rows, operation_time) = self
            .execute_request_as(
                query,
                params,
                preference,
                read_concern,
                write_concern,
                statement_timeout_ms,
                location,
            )
            .await?;
        self.observe(operation_time);
        Ok((rows, operation_time))
    }

    /// Low-level request executor shared by all public methods.
    ///
    /// Returns the decoded rows **and** the receipt's operation time from
    /// `QueryStats` so causal methods can wrap it in a [`CausalToken`]. An
    /// absent `preference` and concern leave the setting to the server. A
    /// read whose preference lets this client choose where it goes, when the
    /// client reaches several endpoints, goes as one unary call there; the
    /// rest take the client's transport. `statement_timeout_ms` is the time
    /// the statement still has, as the wire names it.
    #[allow(clippy::too_many_arguments)]
    async fn execute_request_as(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        preference: Option<ReadPreference>,
        read_concern: Option<ReadConcern>,
        write_concern: Option<WriteConcern>,
        statement_timeout_ms: Option<u64>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, u64), ClientError> {
        let proto_params: HashMap<_, _> = params
            .into_iter()
            .map(|(k, v)| (k, value::to_proto(v)))
            .collect();
        self.execute_proto_as(
            query,
            proto_params,
            preference,
            read_concern,
            write_concern,
            statement_timeout_ms,
            location,
        )
        .await
    }

    /// [`Self::execute_request_as`] with the parameters already in their wire
    /// form, which a read sent again after a lost route reuses as they are.
    #[allow(clippy::too_many_arguments)]
    async fn execute_proto_as(
        &mut self,
        query: String,
        proto_params: HashMap<String, proto::common::PropertyValue>,
        preference: Option<ReadPreference>,
        read_concern: Option<ReadConcern>,
        write_concern: Option<WriteConcern>,
        statement_timeout_ms: Option<u64>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, u64), ClientError> {
        let read_preference = preference.map_or(0, ReadPreference::to_proto);

        let routed = preference.and_then(|preference| {
            self.routes
                .as_ref()
                .and_then(|routes| routes.for_read(preference))
        });
        if let Some((at, direct)) = routed {
            let started = std::time::Instant::now();
            // Only a read sent straight to a named leader may be sent again:
            // the copy is kept for that case alone.
            let spare = direct.then(|| (query.clone(), proto_params.clone(), read_concern.clone()));
            let request = ExecuteCypherRequest {
                query,
                parameters: proto_params,
                read_preference,
                read_concern,
                write_concern,
                statement_timeout_ms,
                ..Default::default()
            };
            match (self.unary(Some(at), request, location).await, spare) {
                // A leader named on a forwarded answer that can no longer be
                // connected to: the read never left, so it goes on as if none
                // had been named, to the fastest endpoint or the one the
                // client was built for, with what is left of the same
                // statement's time. Any answer the leader gave, an
                // UNAVAILABLE included, is the caller's: the read may have
                // run there.
                (Err(ClientError::Server(status)), Some((query, proto_params, read_concern)))
                    if never_sent(status.status()) =>
                {
                    if let Some(routes) = self.routes.as_mut() {
                        routes.forget_direct();
                    }
                    let left = remaining_ms(statement_timeout_ms, started)?;
                    return Box::pin(self.execute_proto_as(
                        query,
                        proto_params,
                        preference,
                        read_concern,
                        write_concern,
                        left,
                        location,
                    ))
                    .await;
                }
                (answered, _) => return answered,
            }
        }

        if self.config.transport == Transport::Session {
            let link = self.session().await?;
            return execute_on_session(
                &link,
                Execute {
                    query,
                    parameters: proto_params,
                    // Auto-commit, as on the unary path.
                    txid: Vec::new(),
                    read_concern,
                    write_concern,
                    read_preference: (read_preference != 0).then_some(read_preference),
                    source: location.map(source::statement_source),
                    // Unbound: execute_operation names the operation.
                    operation: None,
                    statement_timeout_ms,
                    // Only a transaction's statement reads for update.
                    for_update: false,
                },
                STATEMENT_BATCHES,
                None,
            )
            .await;
        }

        let request = ExecuteCypherRequest {
            query,
            parameters: proto_params,
            read_preference,
            read_concern,
            write_concern,
            // Vector settings are named in a hint in the query, or by the
            // server's defaults.
            vector_consistency: 0,
            vector_build_wait_ms: None,
            // The server's memory limit; a session's `SET query_memory_limit_mb`
            // names another.
            query_memory_limit_mb: None,
            // Unbound: execute_operation names the operation.
            operation: None,
            statement_timeout_ms,
        };
        self.unary(None, request, location).await
    }

    /// An autonomous write carrying `operation`, over the client's transport.
    async fn execute_bound(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        operation: Option<OperationRef>,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, u64), ClientError> {
        let parameters: HashMap<_, _> = params
            .into_iter()
            .map(|(k, v)| (k, value::to_proto(v)))
            .collect();
        let wire_operation = operation.map(OperationRef::to_proto);
        // What the write reads, it reads in the client's causal session.
        let read_concern = self.session_read_concern();
        if self.config.transport == Transport::Session {
            let link = self.session().await?;
            return execute_on_session(
                &link,
                Execute {
                    query,
                    parameters,
                    txid: Vec::new(),
                    read_concern,
                    write_concern: None,
                    read_preference: None,
                    source: location.map(source::statement_source),
                    operation: wire_operation,
                    statement_timeout_ms: self.config.statement_timeout_ms(),
                    for_update: false,
                },
                STATEMENT_BATCHES,
                operation,
            )
            .await;
        }
        let request = ExecuteCypherRequest {
            query,
            parameters,
            read_concern,
            operation: wire_operation,
            statement_timeout_ms: self.config.statement_timeout_ms(),
            ..Default::default()
        };
        self.unary(None, request, location)
            .await
            .map_err(|error| classify_unary(operation, error))
    }

    /// Send `request` as one unary call to the routed member `to` (an index
    /// into the routes), or to the endpoint the client was built for, take
    /// the routing hints its response carries, and decode its rows and
    /// operation time.
    async fn unary(
        &mut self,
        to: Option<usize>,
        request: ExecuteCypherRequest,
        location: Option<&'static Location<'static>>,
    ) -> Result<(Vec<Row>, u64), ClientError> {
        let mut request = tonic::Request::new(request);
        self.config
            .attach_namespace_and_credentials(request.metadata_mut());
        if let Some(loc) = location {
            source::inject_grpc_metadata(request.metadata_mut(), loc, &self.config);
        }

        // Borrowed for the call alone: the client it names is used in place.
        debug_assert!(
            to.is_none() || self.routes.is_some(),
            "a route without routes"
        );
        let cypher = match (to, self.routes.as_mut()) {
            (Some(at), Some(routes)) => routes.client_mut(at),
            _ => &mut self.cypher,
        };
        let response = cypher.execute_cypher(request).await?;
        if let Some(routes) = self.routes.as_mut() {
            routes.observe(response.metadata());
        }
        let body = response.into_inner();

        let operation_time = operation_time(body.stats.as_ref());

        let columns = body.columns;
        let rows = body
            .rows
            .into_iter()
            .map(|row| {
                columns
                    .iter()
                    .zip(row.values)
                    .map(|(col, pv)| Ok((col.clone(), value::from_proto(pv)?)))
                    .collect::<Result<Row, ClientError>>()
            })
            .collect::<Result<_, _>>()?;

        Ok((rows, operation_time))
    }
}

/// The operation time a statement's receipt names; zero when it names none.
fn operation_time(stats: Option<&proto::query::QueryStats>) -> u64 {
    stats
        .and_then(|s| s.receipt.as_ref())
        .map_or(0, |r| r.operation_time)
}

/// Rows of one statement buffered in the session before its reader is waited
/// on: a few batches, enough that the stream does not stall on a reader that
/// is merely collecting.
const STATEMENT_BATCHES: usize = 16;

/// A unary write's error, typed for the operation it carried: a settled
/// operation, an outcome the server does not know, or a status with no
/// server reason that a lost call ends with (the request may have been
/// applied), each of which only resolving the operation settles.
fn classify_unary(operation: Option<OperationRef>, error: ClientError) -> ClientError {
    let Some(op) = operation else {
        return error;
    };
    if let ClientError::Server(server) = &error
        && server.reason().is_none()
        && matches!(
            server.code(),
            tonic::Code::Unavailable
                | tonic::Code::Unknown
                | tonic::Code::Cancelled
                | tonic::Code::DeadlineExceeded
        )
    {
        return ClientError::OutcomeUnknown {
            operation: op,
            cause: Box::new(error),
        };
    }
    transaction::settle(operation, error)
}

/// Whether a call failed before any of it was sent: no connection to its
/// endpoint could be made, or the connection it was handed to had ended
/// before opening its stream. The transport reports exactly those as a
/// [`tonic::ConnectError`], which tonic keeps in the status's source chain.
/// Any other failure, a lost answer, a server's answer or the caller's own
/// cancellation included, proves nothing about what was sent.
fn never_sent(status: &tonic::Status) -> bool {
    let mut source = std::error::Error::source(status);
    while let Some(error) = source {
        if error.is::<tonic::ConnectError>() {
            return true;
        }
        source = error.source();
    }
    false
}

/// What is left of a statement's `limit` (milliseconds, as the wire names
/// it) since `started`, for the statement passed on: `None` keeps the
/// server's limit and 0 stays no limit. A limit already spent is refused
/// with DEADLINE_EXCEEDED: the statement is not sent again past its time.
fn remaining_ms(
    limit: Option<u64>,
    started: std::time::Instant,
) -> Result<Option<u64>, ClientError> {
    let Some(limit) = limit.filter(|&limit| limit > 0) else {
        return Ok(limit);
    };
    let spent = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    match limit.checked_sub(spent).filter(|&left| left > 0) {
        Some(left) => Ok(Some(left)),
        None => Err(tonic::Status::deadline_exceeded(
            "the statement's time ran out before it could be passed on",
        )
        .into()),
    }
}

/// Run `execute` on the session and collect its cursor: the column header,
/// every row batch, and the applied index its end reports. For a write
/// carrying `operation`, an answer lost after the frame left the client is
/// [`ClientError::OutcomeUnknown`]; a frame never queued was not submitted.
pub(crate) async fn execute_on_session(
    link: &session::SessionLink,
    execute: Execute,
    batches: usize,
    operation: Option<OperationRef>,
) -> Result<(Vec<Row>, u64), ClientError> {
    let (id, mut answers) = link.request(batches)?;
    // Dropped before its answer ends (a `select!`, a timeout), the statement
    // is cancelled at the server and its answer is no longer routed.
    let mut pending = session::Unanswered::new(link, id);
    let collected = async {
        pending.send(client_frame::Op::Execute(execute)).await?;
        let mut columns: Vec<String> = Vec::new();
        let mut rows: Vec<Row> = Vec::new();
        loop {
            let Some(frame) = answers.recv().await else {
                return Err(match operation {
                    Some(operation) => ClientError::OutcomeUnknown {
                        operation,
                        cause: Box::new(ClientError::SessionClosed),
                    },
                    None => ClientError::SessionClosed,
                });
            };
            match frame.event {
                Some(server_frame::Event::CursorOpen(open)) => columns = open.columns,
                Some(server_frame::Event::Rows(batch)) => {
                    for row in batch.rows {
                        rows.push(
                            columns
                                .iter()
                                .zip(row.values)
                                .map(|(col, pv)| Ok((col.clone(), value::from_proto(pv)?)))
                                .collect::<Result<Row, ClientError>>()?,
                        );
                    }
                }
                Some(server_frame::Event::CursorEnd(end)) => {
                    return Ok((rows, operation_time(end.stats.as_ref())));
                }
                Some(server_frame::Event::Error(error)) => {
                    let error = ClientError::from(session::error_status(error));
                    return Err(transaction::settle(operation, error));
                }
                other => return Err(ClientError::UnexpectedAnswer(format!("{other:?}"))),
            }
        }
    }
    .await;
    // Ended one way or another: an answer that broke off mid-way, or a
    // session lost, leaves nothing to cancel either.
    pending.answered();
    collected
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
