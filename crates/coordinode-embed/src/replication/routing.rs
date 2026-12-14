//! Whole commands carried from the member a client reached (the ingress) to
//! the member that runs them: an autonomous statement to the leader, a
//! transaction's commands to the leader that holds it.
//!
//! The executing member selects the view, evaluates, validates and commits;
//! the ingress never ships a write set it evaluated itself. A command is
//! routed once: a member that cannot run it answers with the refusal that
//! says why, and the ingress decides what to tell its client.
//!
//! The library owns the transport and the encoding, the encoding of failures
//! included. What runs a command at the executing member is a
//! [`CommandExecutor`]: the server brings its own, which fences and records
//! commands the way it does for its own clients. A command that ran and
//! failed answers with its [`DatabaseError`] in the body of the answer, so the
//! ingress returns the same error the executing member raised; a failure to
//! deliver the answer is never mistaken for one.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use coordinode_core::budget::CancelFlag;
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::{Value, VectorConsistencyMode};
use coordinode_core::txn::command::{
    ActingContext, AdmissionSignal, ExpectedVersion, Principal, TimeoutOutcome, TransactionId,
};
use coordinode_core::txn::operation::OperationDescriptor;
use coordinode_core::txn::read_concern::{HistoryId, HistoryPosition, ReadConcernLevel, Readiness};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};
use coordinode_query::advisor::source::SourceContext;
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::proto::internode::routing as wire;
use coordinode_raft::read_fence::ReadPreference;
pub use coordinode_session::{
    Claim, CommandSlot, CommandSlots, SessionSlots, SlotCount, SlotWait, SlotWaitEnd,
};
use coordinode_wire::peer::PeerConnectInfo;
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use tonic::{Code, Request, Response, Status};

use crate::db::{DatabaseError, PeerFailure, TransactionEnd};
use crate::operation::{IssuerId, OperationOutcome, Resolve};
use coordinode_core::group::DeploymentId;
use wire::command_routing_service_client::CommandRoutingServiceClient;
use wire::command_routing_service_server::{CommandRoutingService, CommandRoutingServiceServer};
use wire::routed_statement_event::Event;

mod errors;
pub use errors::{ERROR_CODEC_VERSION, MAX_ROUTED_ERROR};

/// Request metadata naming the error encoding the ingress reads.
const CODEC_HEADER: &str = "cn-routed-error-codec";

/// Response metadata of a call refused before it was read: the command did
/// not run. Its value says why.
const REFUSED_HEADER: &str = "cn-routing-refused";

/// The default of [`RoutingLimits::row_batch_bytes`].
const ROW_BATCH_BYTES: usize = 1 << 20;

/// The default of [`RoutingLimits::frames_ahead`].
const FRAMES_AHEAD: u32 = 4;

/// The default of [`RoutingLimits::commands`]: tokio's default bound on
/// blocking threads, which is where commands run.
const COMMANDS: usize = 512;

/// The default of [`RoutingLimits::session_commands`]: half of
/// [`COMMANDS`], so one session leaves room for the others.
const SESSION_COMMANDS: usize = 256;

/// The default of [`RoutingLimits::waiting_commands`]: as many commands
/// waiting for a slot as run, each holding only its request meanwhile.
const WAITING_COMMANDS: usize = COMMANDS;

/// [`COMMANDS`] as slots.
const COMMAND_SLOTS: SlotCount = match SlotCount::new(COMMANDS) {
    Some(slots) => slots,
    None => unreachable!(),
};

/// [`SESSION_COMMANDS`] as slots.
const SESSION_COMMAND_SLOTS: SlotCount = match SlotCount::new(SESSION_COMMANDS) {
    Some(slots) => slots,
    None => unreachable!(),
};

/// The largest message a member takes from another on this service: a batch
/// of rows that holds one very large row.
pub const MAX_ROUTED_MESSAGE: usize = 64 << 20;

/// What the executing member lets commands hold. A command past a bound on
/// running commands waits for a slot within its time, in a bounded number of
/// waiting places; one past those too is refused before it runs, and its
/// sender learns it did not run. What is queued for a routing session's
/// replies is bounded by these together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutingLimits {
    /// Commands running on this member at once: routed by its peers and
    /// sent by a server's own clients together.
    pub commands: usize,
    /// Commands of one session running at once: one peer's routing session,
    /// or one client's session. As many more of one session may wait for a
    /// slot, or for an earlier command of their transaction.
    pub session_commands: usize,
    /// Commands waiting for a slot on this member at once, from every
    /// session and single call together; zero for none, every command past
    /// the slots then being refused at once.
    pub waiting_commands: usize,
    /// Frames of one answer sent ahead of the ingress taking them.
    pub frames_ahead: u32,
    /// The encoded size a batch of rows grows to before it is sent.
    pub row_batch_bytes: usize,
}

/// [`RoutingLimits`] the member cannot hold to.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("routing limits: {0}")]
pub struct InvalidRoutingLimits(String);

impl RoutingLimits {
    /// Check that every bound is one the member can keep.
    ///
    /// # Errors
    ///
    /// [`InvalidRoutingLimits`] naming a bound that is zero, more commands
    /// than a semaphore counts, or a reply bound past `usize`.
    pub fn check(self) -> Result<CheckedRoutingLimits, InvalidRoutingLimits> {
        let slots = |name: &str, commands: usize| {
            SlotCount::new(commands).ok_or_else(|| {
                InvalidRoutingLimits(format!(
                    "{name} is {commands}; it must be from 1 to {}",
                    SlotCount::MAX
                ))
            })
        };
        let command_slots = slots("commands", self.commands)?;
        let session_command_slots = slots("session_commands", self.session_commands)?;
        if self.frames_ahead == 0 {
            return Err(InvalidRoutingLimits("frames_ahead is 0".to_owned()));
        }
        if self.row_batch_bytes == 0 {
            return Err(InvalidRoutingLimits("row_batch_bytes is 0".to_owned()));
        }
        let Some(session_replies) = self.session_replies() else {
            return Err(InvalidRoutingLimits(format!(
                "session_commands {} times frames_ahead {} plus 4 passes usize",
                self.session_commands, self.frames_ahead
            )));
        };
        Ok(CheckedRoutingLimits {
            limits: self,
            session_replies,
            command_slots,
            session_command_slots,
        })
    }

    /// Replies a session may leave unread before it is ended: what its
    /// running commands produce at most (an admission, the frames their
    /// credit allows and the frame that ends each), as many refusals again
    /// as it may run commands, and one for each it may have waiting for a
    /// slot. `None` past `usize`.
    fn session_replies(&self) -> Option<usize> {
        usize::try_from(self.frames_ahead)
            .ok()?
            .checked_add(4)?
            .checked_mul(self.session_commands)
    }
}

/// [`RoutingLimits`] that passed [`RoutingLimits::check`], with the reply
/// bound they give.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckedRoutingLimits {
    limits: RoutingLimits,
    session_replies: usize,
    command_slots: SlotCount,
    session_command_slots: SlotCount,
}

impl CheckedRoutingLimits {
    /// The limits checked.
    pub fn limits(&self) -> RoutingLimits {
        self.limits
    }

    /// New slots for the commands these limits allow, member-wide and per
    /// session, with their places to wait for one.
    pub fn command_slots(&self) -> CommandSlots {
        CommandSlots::new(
            self.command_slots,
            self.session_command_slots,
            self.limits.waiting_commands,
        )
    }
}

impl Default for CheckedRoutingLimits {
    fn default() -> Self {
        Self {
            limits: RoutingLimits::default(),
            // The defaults are small constants: no bound overflows.
            session_replies: (FRAMES_AHEAD as usize + 4) * SESSION_COMMANDS,
            command_slots: COMMAND_SLOTS,
            session_command_slots: SESSION_COMMAND_SLOTS,
        }
    }
}

impl Default for RoutingLimits {
    fn default() -> Self {
        Self {
            commands: COMMANDS,
            session_commands: SESSION_COMMANDS,
            waiting_commands: WAITING_COMMANDS,
            frames_ahead: FRAMES_AHEAD,
            row_batch_bytes: ROW_BATCH_BYTES,
        }
    }
}

/// The settings a routed statement runs under, as its ingress resolved them.
/// `None` leaves the setting to the executing member.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoutedSettings {
    /// What the read may observe.
    pub read_concern: Option<ReadConcernLevel>,
    /// Causal lower bound in commit timestamps.
    pub after_ts: Option<u64>,
    /// Causal position in one history's log.
    pub after_position: Option<HistoryPosition>,
    /// What the read does while the state it needs is not ready: wait within
    /// the statement's deadline, or refuse at once.
    pub readiness: Readiness,
    /// Timestamp a snapshot read is pinned to.
    pub at_timestamp: Option<u64>,
    /// When a write is acknowledged.
    pub write_concern: Option<WriteConcern>,
    /// Vector consistency below a hint in the query.
    pub vector_consistency: Option<VectorConsistencyMode>,
    /// Bound on waiting for a vector index still being built.
    pub vector_build_wait: Option<Duration>,
    /// Memory limit of the statement in bytes.
    pub query_memory_limit: Option<u64>,
    /// The members the read may be served by, for a read forwarded because
    /// its ingress was behind its bound; `None` reads at the leader.
    pub read_preference: Option<ReadPreference>,
}

/// One statement to run at the member that executes it.
#[derive(Debug, Clone)]
pub struct RoutedStatement {
    /// The namespace the statement's session is bound to: it runs there.
    pub namespace: String,
    /// Who the statement acts for, as the ingress verified it.
    pub actor: ActingContext,
    /// The statement's text.
    pub query: String,
    /// Its parameters.
    pub params: HashMap<String, Value>,
    /// The settings it runs under.
    pub settings: RoutedSettings,
    /// The transaction it runs in; `None` commits it on its own.
    pub transaction: Option<TransactionId>,
    /// The client operation an autonomous statement carries out.
    pub operation: Option<OperationDescriptor>,
    /// What is left of the caller's deadline.
    pub deadline: Option<Duration>,
    /// Where in the client's code it was issued.
    pub source: Option<SourceContext>,
    /// On the first statement of a transaction: how the transaction opens.
    /// It opens and the statement runs in it in one call, with no separate
    /// begin before it.
    pub start: Option<TransactionStart>,
    /// The transaction's statement reads for update
    /// ([`crate::db::StatementOptions::for_update`]).
    pub for_update: bool,
}

/// How the command that starts a transaction opens it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransactionStart {
    /// The read concern of its statements; the leader's when `None`.
    pub read_concern: Option<ReadConcernLevel>,
    /// The write concern of its commit; the leader's when `None`.
    pub write_concern: Option<WriteConcern>,
    /// What ends it when it stays idle; the leader's setting when `None`.
    pub timeout_outcome: Option<TimeoutOutcome>,
    /// The client operation its commit carries out.
    pub operation: Option<OperationDescriptor>,
    /// Causal lower bound of its snapshot; none when `None`.
    pub after_ts: Option<u64>,
    /// What its start does while that bound is not met yet.
    pub readiness: Readiness,
}

impl RoutedBegin {
    /// Open `transaction` in `namespace` for `actor` as `start` says.
    pub fn new(
        namespace: String,
        transaction: TransactionId,
        actor: ActingContext,
        start: TransactionStart,
    ) -> Self {
        Self {
            namespace,
            transaction,
            actor,
            read_concern: start.read_concern,
            write_concern: start.write_concern,
            timeout_outcome: start.timeout_outcome,
            operation: start.operation,
            after_ts: start.after_ts,
            readiness: start.readiness,
            deadline: None,
        }
    }

    /// The same begin, ending at `until`, its caller's deadline: what is
    /// left of it travels with the begin.
    #[must_use]
    pub fn until(self, until: Option<std::time::Instant>) -> Self {
        Self {
            deadline: until,
            ..self
        }
    }

    /// How the transaction opens, as a start says it.
    pub fn start(&self) -> TransactionStart {
        TransactionStart {
            read_concern: self.read_concern,
            write_concern: self.write_concern,
            timeout_outcome: self.timeout_outcome,
            operation: self.operation,
            after_ts: self.after_ts,
            readiness: self.readiness,
        }
    }
}

/// What a finished statement reports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutedStats {
    /// Nodes it created.
    pub nodes_created: i64,
    /// Nodes it deleted.
    pub nodes_deleted: i64,
    /// Relationships it created.
    pub edges_created: i64,
    /// Relationships it deleted.
    pub edges_deleted: i64,
    /// Properties it set.
    pub properties_set: i64,
    /// Log index its own commit was applied at; zero for none.
    pub applied_index: u64,
    /// Timestamp its own commit landed at; zero for none.
    pub commit_ts: u64,
    /// Log index the read was served at on the executing member.
    pub read_index: u64,
    /// What a read on a read-only member is as of; zero otherwise.
    pub read_as_of_ts: u64,
    /// The timestamp it read at; zero for none.
    pub read_ts: u64,
    /// Whether the executing member led its group when it served it.
    pub served_by_leader: bool,
}

/// A statement's answer: its columns, its rows in column order and its
/// statistics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoutedAnswer {
    /// The column names.
    pub columns: Vec<String>,
    /// The rows, each a value per column.
    pub rows: Vec<Vec<Value>>,
    /// What the statement reports.
    pub stats: RoutedStats,
}

/// Open an interactive transaction at the leader.
#[derive(Debug, Clone)]
pub struct RoutedBegin {
    /// The namespace the transaction's session is bound to: it runs there.
    pub namespace: String,
    /// The ID the client drew for it.
    pub transaction: TransactionId,
    /// Who the transaction acts for; every later command must act for the
    /// same.
    pub actor: ActingContext,
    /// The read concern of its statements; the leader's when `None`.
    pub read_concern: Option<ReadConcernLevel>,
    /// The write concern of its commit; the leader's when `None`.
    pub write_concern: Option<WriteConcern>,
    /// What ends it when it stays idle; the leader's setting when `None`.
    pub timeout_outcome: Option<TimeoutOutcome>,
    /// The client operation its commit carries out.
    pub operation: Option<OperationDescriptor>,
    /// Causal lower bound of its snapshot; none when `None`.
    pub after_ts: Option<u64>,
    /// What its start does while that bound is not met yet.
    pub readiness: Readiness,
    /// The caller's deadline: the start's wait for its bound ends there, and
    /// the transaction is then not opened. What is left of it crosses the
    /// wire.
    pub deadline: Option<std::time::Instant>,
}

/// Commit an interactive transaction at the leader.
#[derive(Debug, Clone)]
pub struct RoutedCommit {
    /// The namespace the transaction runs in.
    pub namespace: String,
    /// Who the commit acts for.
    pub actor: ActingContext,
    /// The transaction.
    pub transaction: TransactionId,
    /// The client operation the commit carries out; the one its begin named
    /// when `None`.
    pub operation: Option<OperationDescriptor>,
    /// What is left of the caller's deadline.
    pub deadline: Option<Duration>,
    /// The node versions the caller built its statements on.
    pub expect: Vec<ExpectedVersion>,
    /// How long the commit waits its turn behind the commits already
    /// admitted on its keys; `None` refuses at once on an overlap. See
    /// [`crate::db::CommitOptions::overlap_wait`].
    pub overlap_wait: Option<Duration>,
}

/// Roll back an interactive transaction at the leader.
#[derive(Debug, Clone)]
pub struct RoutedRollback {
    /// The namespace the transaction runs in.
    pub namespace: String,
    /// Who the rollback acts for.
    pub actor: ActingContext,
    /// The transaction.
    pub transaction: TransactionId,
    /// The client did not ask for it: the stream a statement of the
    /// transaction ran on was lost.
    pub abandoned: bool,
}

impl RoutedRollback {
    /// Why the transaction ends.
    pub fn end(&self) -> TransactionEnd {
        if self.abandoned {
            TransactionEnd::StreamLost
        } else {
            TransactionEnd::RolledBack
        }
    }
}

/// A call on the records of client operations, decided by the leader's log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutedOperationCall {
    /// Enroll a new incarnation of this issuer.
    Enroll(IssuerId),
    /// Resolve an operation's outcome, excluding it through the log first
    /// when nothing is recorded of it and `Resolve::Exclude` asks for that.
    Resolve(OperationDescriptor, Resolve),
    /// Release the outcomes of these settled operations.
    Acknowledge(Vec<OperationDescriptor>),
    /// Retire the operations of the descriptor's incarnation numbered below
    /// its sequence.
    Retire(OperationDescriptor),
}

/// The answer to a [`RoutedOperationCall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedOperationAnswer {
    /// The incarnation an enrollment opened.
    Enrolled {
        /// Its number.
        incarnation: u64,
        /// The first operation number it hands out.
        next_sequence: u64,
        /// The deployment that enrolled it.
        deployment: DeploymentId,
    },
    /// How a resolved operation stands.
    Outcome(OperationOutcome),
    /// A release or retirement is done.
    Done,
}

/// Runs the commands other members route here.
///
/// Every method blocks: a write commits through consensus inside it, so the
/// service calls it from the blocking pool. A failure is the error the
/// command failed with here, which the ingress returns as it is.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot run commands routed from other members",
    label = "not a command executor",
    note = "implement `CommandExecutor` over the statement path that serves this member's own clients, so a routed command is fenced, run and refused the same way"
)]
pub trait CommandExecutor: Send + Sync + 'static {
    /// Run `statement`, writing its rows to `answer` as they are produced,
    /// and return its statistics. A statement of a transaction tells
    /// `admitted` when it has its place in the transaction's order; one that
    /// ends meanwhile was cancelled through `cancel`, and one whose
    /// [`AnswerWriter::row`] says the ingress left may stop. Every stage of
    /// it ends by `deadline`, the end this member fixed when the statement
    /// arrived; `statement.deadline` is only what crossed the wire.
    ///
    /// # Errors
    ///
    /// What the statement failed with, before or after rows were written.
    fn execute(
        &self,
        statement: RoutedStatement,
        cancel: &CancelFlag,
        admitted: &AdmissionSignal,
        answer: &mut AnswerWriter,
        deadline: Option<std::time::Instant>,
    ) -> Result<RoutedStats, DatabaseError>;

    /// Open a transaction under the ID the client drew, unless `cancel` is
    /// thrown or the begin's deadline passes first: then it opens nothing.
    ///
    /// # Errors
    ///
    /// Why the transaction was not opened.
    fn begin(&self, begin: RoutedBegin, cancel: &CancelFlag) -> Result<(), DatabaseError>;

    /// Commit a transaction this member holds, ending its waits by
    /// `deadline`, the end this member fixed when the commit arrived.
    ///
    /// # Errors
    ///
    /// What the commit failed with.
    fn commit(
        &self,
        commit: RoutedCommit,
        cancel: &CancelFlag,
        deadline: Option<std::time::Instant>,
    ) -> Result<CommitReceipt, DatabaseError>;

    /// Roll back a transaction this member holds.
    ///
    /// # Errors
    ///
    /// Why the rollback was refused.
    fn rollback(&self, rollback: RoutedRollback) -> Result<(), DatabaseError>;

    /// Carry out a call on operation records, acting for `actor`.
    ///
    /// # Errors
    ///
    /// Why the call was refused.
    fn operation(
        &self,
        actor: ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, DatabaseError>;

    /// Admit the statement in `statement` on the runtime before it runs:
    /// its read fence and any causal wait it allows run there, holding no
    /// thread, until `cancel` is thrown. An executor that admits it takes it
    /// out of `statement` and returns the admission, whose
    /// [`PreparedRouted::run`] runs what is left on the blocking pool; one
    /// that does not leaves it, and the statement runs through
    /// [`Self::execute`] as a whole. Both end by `deadline`, as in
    /// [`Self::execute`].
    ///
    /// The returned future fails with the admission's refusal.
    fn prepare(
        &self,
        _statement: &mut Option<RoutedStatement>,
        _cancel: &CancelFlag,
        _deadline: Option<std::time::Instant>,
    ) -> Option<RoutedPreparing> {
        None
    }

    /// Wait on the runtime, holding no thread, for what `begin` waits for
    /// before [`Self::begin`] runs (its causal bound), until `cancel` is
    /// thrown; `None` when nothing does. The start's own wait is then met at
    /// once.
    fn prepare_begin(&self, _begin: &RoutedBegin, _cancel: &CancelFlag) -> Option<RoutedWait> {
        None
    }
}

/// A routed statement [`CommandExecutor::prepare`] admitted: what is left of
/// it runs on the blocking pool.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an admitted routed statement",
    label = "needs `PreparedRouted`",
    note = "a `CommandExecutor` returns one from `prepare`"
)]
pub trait PreparedRouted: Send {
    /// Run the statement, writing its rows to `answer`, and return its
    /// statistics, as [`CommandExecutor::execute`] does. Blocking.
    ///
    /// # Errors
    ///
    /// What the statement failed with.
    fn run(
        self: Box<Self>,
        admitted: &AdmissionSignal,
        answer: &mut AnswerWriter,
    ) -> Result<RoutedStats, DatabaseError>;
}

/// What [`CommandExecutor::prepare`] returns when it admits a statement.
pub type RoutedPreparing = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Box<dyn PreparedRouted>, DatabaseError>> + Send>,
>;

/// What [`CommandExecutor::prepare_begin`] returns when a start waits.
pub type RoutedWait =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), DatabaseError>> + Send>>;

/// The refusal reason of a command the executing member had no slot for.
const REFUSED_BUSY: &str = "busy";

/// The refusal reason of a command whose time ran out while it waited for a
/// slot: it did not run.
const REFUSED_DEADLINE: &str = "deadline";

/// The refusal reason of a command cancelled while it waited for a slot: it
/// did not run.
const REFUSED_CANCELLED: &str = "cancelled";

/// Decides, before each command of a session, whether the connection it
/// arrived on may still route commands here.
pub type CommandAdmission = fn(Option<&PeerConnectInfo>) -> Result<(), Status>;

/// The service a member serves its peers the commands they route with.
pub struct CommandRoutingHandler<E> {
    executor: Arc<E>,
    admit: Option<CommandAdmission>,
    limits: RoutingLimits,
    /// Replies one session may leave unread.
    session_replies: usize,
    /// The member's slots for running commands, shared by its sessions and
    /// by the member's own clients.
    slots: CommandSlots,
}

impl<E: CommandExecutor> CommandRoutingHandler<E> {
    /// A handler that runs routed commands through `executor`, within the
    /// default [`RoutingLimits`].
    pub fn new(executor: Arc<E>) -> Self {
        Self::limited(executor, CheckedRoutingLimits::default())
    }

    /// A handler that runs routed commands through `executor` within
    /// `limits`, in slots of its own.
    pub fn limited(executor: Arc<E>, limits: CheckedRoutingLimits) -> Self {
        Self {
            executor,
            admit: None,
            session_replies: limits.session_replies,
            slots: limits.command_slots(),
            limits: limits.limits,
        }
    }

    /// Run routed commands in `slots`, the member's, shared with its own
    /// clients' commands, instead of slots of the handler's own.
    #[must_use]
    pub fn sharing(mut self, slots: CommandSlots) -> Self {
        self.slots = slots;
        self
    }

    /// Check every command of a session with `admit` before it runs, not
    /// only the session's opening: a credential that expired or was
    /// withdrawn while the session stayed open stops the commands after it.
    #[must_use]
    pub fn admitting(mut self, admit: CommandAdmission) -> Self {
        self.admit = Some(admit);
        self
    }

    /// The handler as a gRPC service taking messages up to
    /// `max_decoding_bytes`.
    pub fn into_service(self, max_decoding_bytes: usize) -> CommandRoutingServiceServer<Self> {
        CommandRoutingServiceServer::new(self).max_decoding_message_size(max_decoding_bytes)
    }
}

/// A session refused before any command of it was read, for `why`: none of
/// them ran, which the ingress learns from the metadata rather than the text.
fn refused(status: Status, why: &'static str) -> Status {
    let mut status = status;
    status
        .metadata_mut()
        .insert(REFUSED_HEADER, MetadataValue::from_static(why));
    status
}

/// Refuse `request` unless its ingress reads the error encoding this member
/// writes.
fn check_codec<T>(request: &Request<T>) -> Result<(), Status> {
    let theirs = request
        .metadata()
        .get(CODEC_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u32>().ok());
    if theirs == Some(ERROR_CODEC_VERSION) {
        return Ok(());
    }
    Err(refused(
        Status::failed_precondition(format!(
            "the ingress reads routed errors in encoding {theirs:?}, this member writes \
             encoding {ERROR_CODEC_VERSION}"
        )),
        "codec",
    ))
}

/// The replies of one session, queued for its stream until the stream takes
/// them. A reading ingress keeps few here: a running command has at most
/// its admission, the frames its credit allows and the one that ends it.
/// One that sends commands and stops reading would grow the queue with each
/// command it is answered, refusals included, so a reply past `limit` is
/// not queued: the session ends instead, as a stream past its flow-control
/// window does, whether or not its stream is read again.
#[derive(Clone)]
struct Replies {
    sender: tokio::sync::mpsc::UnboundedSender<Result<wire::RoutedReply, Status>>,
    queue: Arc<ReplyQueue>,
}

/// How many of a session's replies wait for its stream, and the signals that
/// end the session once there would be more.
struct ReplyQueue {
    queued: AtomicUsize,
    limit: usize,
    overrun: AtomicBool,
    /// Ends the stream; taken once.
    // no-std: spin::Mutex; taken once, on overrun.
    end_stream: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    /// Ends the session's reader, which stops what still runs for it.
    end_reader: tokio::sync::Notify,
}

impl ReplyQueue {
    /// A reply did not fit: the session ends, its stream and reader told
    /// apart from any reply.
    fn overrun(&self) {
        if self.overrun.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(end) = self.end_stream.lock().take()
            && end.send(()).is_err()
        {
            tracing::trace!("a routing session's stream was gone before its overrun");
        }
        // Stored for a reader not yet waiting.
        self.end_reader.notify_one();
    }
}

/// The session is over; the reply reaches nobody.
struct SessionGone;

impl Replies {
    /// A queue that ends its session rather than hold more than `limit`
    /// replies, and the stream that takes them.
    fn new(limit: usize) -> (Self, ReplyStream) {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        let (end_stream, ended) = tokio::sync::oneshot::channel();
        let queue = Arc::new(ReplyQueue {
            queued: AtomicUsize::new(0),
            limit,
            overrun: AtomicBool::new(false),
            end_stream: parking_lot::Mutex::new(Some(end_stream)),
            end_reader: tokio::sync::Notify::new(),
        });
        (
            Self {
                sender,
                queue: Arc::clone(&queue),
            },
            ReplyStream {
                receiver,
                queue,
                end: ended,
                ended: false,
            },
        )
    }

    fn send(&self, reply: Result<wire::RoutedReply, Status>) -> Result<(), SessionGone> {
        let queue = &self.queue;
        if queue.overrun.load(Ordering::Acquire) {
            return Err(SessionGone);
        }
        // A place is taken before the reply is queued and given back after
        // the stream takes it, so the queue never holds more than `limit`.
        let mut queued = queue.queued.load(Ordering::Acquire);
        loop {
            if queued >= queue.limit {
                queue.overrun();
                return Err(SessionGone);
            }
            // Below the limit, which is a usize: one more does not overflow.
            match queue.queued.compare_exchange_weak(
                queued,
                queued + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(now) => queued = now,
            }
        }
        self.sender.send(reply).map_err(|_| {
            queue.queued.fetch_sub(1, Ordering::AcqRel);
            SessionGone
        })
    }

    /// Resolves once the session is over: its stream gone, or a reply that
    /// did not fit.
    async fn closed(&self) {
        if self.queue.overrun.load(Ordering::Acquire) {
            return;
        }
        tokio::select! {
            () = self.sender.closed() => {}
            () = self.queue.end_reader.notified() => {}
        }
    }
}

/// The session's replies as its gRPC stream reads them.
pub struct ReplyStream {
    receiver: tokio::sync::mpsc::UnboundedReceiver<Result<wire::RoutedReply, Status>>,
    queue: Arc<ReplyQueue>,
    /// Resolves when a reply did not fit.
    end: tokio::sync::oneshot::Receiver<()>,
    ended: bool,
}

impl tokio_stream::Stream for ReplyStream {
    type Item = Result<wire::RoutedReply, Status>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::future::Future;
        use std::task::Poll;

        if self.ended {
            return Poll::Ready(None);
        }
        // The end is looked at before any queued reply: those are dropped
        // with the session.
        if std::pin::Pin::new(&mut self.end).poll(cx).is_ready() {
            self.ended = true;
            self.receiver.close();
            return Poll::Ready(Some(Err(Status::resource_exhausted(format!(
                "the ingress left more than {} routed replies unread",
                self.queue.limit
            )))));
        }
        let next = self.receiver.poll_recv(cx);
        if let Poll::Ready(Some(_)) = next {
            self.queue.queued.fetch_sub(1, Ordering::AcqRel);
        }
        next
    }
}

fn reply(call: u64, reply: wire::routed_reply::Reply) -> Result<wire::RoutedReply, Status> {
    Ok(wire::RoutedReply {
        call,
        reply: Some(reply),
    })
}

/// Queue `answer` to `call`'s ingress. A closed queue means the session is
/// over: the reply has nobody to reach, and whatever still runs for the
/// session is being stopped.
fn queue(replies: &Replies, call: u64, answer: wire::routed_reply::Reply) {
    if replies.send(reply(call, answer)).is_err() {
        tracing::debug!(call, "a routing session ended before its reply");
    }
}

/// How many more frames of one answer the member may send, and whether the
/// ingress still reads it. The statement's thread waits here.
struct Credit {
    // no-std: spin::Mutex with a caller-provided wait; taken twice per frame.
    state: parking_lot::Mutex<CreditState>,
    ready: parking_lot::Condvar,
}

struct CreditState {
    left: u32,
    /// The ingress no longer reads the answer.
    closed: bool,
}

impl Credit {
    fn new(left: u32) -> Self {
        Self {
            state: parking_lot::Mutex::new(CreditState {
                left,
                closed: false,
            }),
            ready: parking_lot::Condvar::new(),
        }
    }

    /// The ingress took `frames` more frames. A grant past what a counter
    /// holds is not something a well-behaved ingress sends: the answer is
    /// treated as no longer read.
    fn grant(&self, frames: u32) {
        let mut state = self.state.lock();
        match state.left.checked_add(frames) {
            Some(left) => state.left = left,
            None => state.closed = true,
        }
        self.ready.notify_one();
    }

    fn close(&self) {
        self.state.lock().closed = true;
        self.ready.notify_one();
    }

    /// Whether the ingress still reads the answer.
    fn open(&self) -> bool {
        !self.state.lock().closed
    }

    /// Wait for room for one frame, until `until` at the latest: room that
    /// comes, or was there, only after `until` is not taken.
    fn take(&self, until: Option<std::time::Instant>) -> Room {
        let mut state = self.state.lock();
        loop {
            if state.closed {
                return Room::Closed;
            }
            if until.is_some_and(|until| std::time::Instant::now() >= until) {
                return Room::OutOfTime;
            }
            if state.left > 0 {
                state.left -= 1;
                return Room::Taken;
            }
            match until {
                // Woken by a grant, a close or the end: the loop tells which.
                Some(until) => {
                    self.ready.wait_until(&mut state, until);
                }
                None => self.ready.wait(&mut state),
            }
        }
    }
}

/// How a wait for one frame's credit ended.
enum Room {
    Taken,
    /// The ingress no longer reads the answer.
    Closed,
    /// The wait's end passed first.
    OutOfTime,
}

/// A statement running for a session: how to stop it.
struct Running {
    cancel: CancelFlag,
    credit: Arc<Credit>,
    /// A statement of a transaction whose answer ended: the transaction's
    /// turn, held until the ingress says it delivered the answer whole. A
    /// cancel, or the session's end, before that abandons the transaction:
    /// the answer is not known to have been taken.
    turn: Option<crate::db::StatementTurn>,
    /// A statement of a transaction whose answer ended and went out: it waits
    /// for its settlement, a turn held or not.
    answered: bool,
    /// The ingress said it delivered the answer whole before it was answered
    /// here.
    settled: bool,
}

impl Running {
    fn stop(&self) {
        self.cancel.cancel();
        self.credit.close();
    }
}

/// Pass on the transaction turn a statement's settled answer held, and say
/// how that went: the statement stands, or why it does not (its transaction
/// ended before the settlement reached it). A statement its executor ran
/// with no turn to hold stands as it is.
fn settlement(turn: Option<crate::db::StatementTurn>) -> wire::routed_reply::Reply {
    settled_reply(turn.map_or(Ok(()), crate::db::StatementTurn::settle))
}

/// The answer to a settlement that ended with `settled`.
fn settled_reply(settled: Result<(), DatabaseError>) -> wire::routed_reply::Reply {
    wire::routed_reply::Reply::Settled(wire::RoutedSettlement {
        error: settled.err().map(errors::encode).unwrap_or_default(),
    })
}

/// The statements a session has running, by the ingress's number.
// no-std: spin::Mutex; taken once per statement start, end, credit and cancel.
type RunningCalls = Arc<parking_lot::Mutex<rustc_hash::FxHashMap<u64, Running>>>;

/// One session at the executing member: reads the ingress's commands, runs
/// each on the blocking pool and queues its replies.
struct ServedSession<E> {
    admit: Option<CommandAdmission>,
    /// The connection the session arrived on, rechecked before each command.
    connection: Option<PeerConnectInfo>,
    /// This session's slots, within the member's.
    slots: SessionSlots,
    commands: SessionCommands<E>,
}

impl<E> Drop for ServedSession<E> {
    /// Whatever still runs has lost its ingress: its client cannot know what
    /// it did, so it stops, and its transaction is aborted; whatever waits
    /// for a slot stops waiting. This runs however the session ends, also
    /// when its task is dropped unfinished, as a runtime shutting down drops
    /// it; a statement left waiting for credit would otherwise never return.
    fn drop(&mut self) {
        let drained: Vec<Running> = self
            .commands
            .running
            .lock()
            .drain()
            .map(|(_, running)| running)
            .collect();
        // A turn still held belongs to an answer its ingress never said it
        // delivered: dropped, it abandons its transaction.
        for running in drained {
            running.stop();
        }
    }
}

/// What runs one session's commands and queues their replies. Cheap to
/// clone: a command waiting for its slot runs from its own task.
struct SessionCommands<E> {
    executor: Arc<E>,
    replies: Replies,
    running: RunningCalls,
    limits: RoutingLimits,
}

impl<E> Clone for SessionCommands<E> {
    fn clone(&self) -> Self {
        Self {
            executor: Arc::clone(&self.executor),
            replies: self.replies.clone(),
            running: Arc::clone(&self.running),
            limits: self.limits,
        }
    }
}

/// A routed command read from its request, before it has its slot.
enum Command {
    /// Boxed as on the wire: a statement is many times the other commands.
    Execute(Box<RoutedStatement>),
    Begin(RoutedBegin),
    Commit(RoutedCommit),
    Operation(ActingContext, RoutedOperationCall),
}

impl Command {
    /// What is left of the time its ingress gave it; `None` for none.
    fn deadline(&self) -> Option<Duration> {
        match self {
            Self::Execute(statement) => statement.deadline,
            Self::Commit(commit) => commit.deadline,
            Self::Begin(begin) => begin
                .deadline
                .map(|until| until.saturating_duration_since(std::time::Instant::now())),
            Self::Operation(..) => None,
        }
    }
}

impl<E: CommandExecutor> ServedSession<E> {
    async fn run(self, mut requests: tonic::Streaming<wire::RoutedRequest>) {
        loop {
            let next = tokio::select! {
                next = requests.message() => next,
                () = self.commands.replies.closed() => break,
            };
            match next {
                Ok(Some(request)) => self.dispatch(request),
                Ok(None) => break,
                Err(status) => {
                    tracing::debug!(%status, "a routing session's ingress went away");
                    break;
                }
            }
        }
        // What still runs is stopped when the session drops.
    }

    fn dispatch(&self, request: wire::RoutedRequest) {
        use wire::routed_request::Request as R;

        let call = request.call;
        let namespace = request.namespace;
        match request.request {
            Some(R::Credit(frames)) => {
                if let Some(running) = self.commands.running.lock().get(&call) {
                    running.credit.grant(frames);
                }
                return;
            }
            Some(R::Cancel(_)) => {
                let mut running = self.commands.running.lock();
                // After its end the ingress let the answer go untaken: the
                // turn it held is dropped, which abandons its transaction.
                if running.get(&call).is_some_and(|r| r.answered) {
                    let left = running.remove(&call);
                    drop(running);
                    drop(left);
                } else if let Some(running) = running.get(&call) {
                    running.stop();
                }
                return;
            }
            Some(R::Settled(_)) => {
                let mut running = self.commands.running.lock();
                let reply = match running.get_mut(&call) {
                    // Its answer is still being put out: it is settled, and
                    // acknowledged, once it is.
                    Some(entry) if !entry.answered => {
                        entry.settled = true;
                        return;
                    }
                    // Delivered whole: the transaction's turn passes on, and
                    // the ingress learns whether the statement stands.
                    Some(entry) => {
                        let turn = entry.turn.take();
                        running.remove(&call);
                        drop(running);
                        settlement(turn)
                    }
                    // A command this session does not run: nothing says its
                    // statement stands.
                    None => {
                        drop(running);
                        settled_reply(Err(DatabaseError::Other(
                            "the member runs no answer of this command to settle".to_owned(),
                        )))
                    }
                };
                queue(&self.commands.replies, call, reply);
                return;
            }
            _ => {}
        }
        // A credential that expired or was withdrawn since the session
        // opened stops the commands that come after it.
        if let Some(admit) = self.admit
            && let Err(status) = admit(self.connection.as_ref())
        {
            self.commands
                .refuse(call, "admission", status.message().to_owned());
            return;
        }
        // A rollback only ends work: a member busy with other commands still
        // runs it, in one of the session's slots for that.
        if let Some(R::Rollback(rollback)) = request.request {
            let Some(slot) = self.slots.take_ending() else {
                self.commands.refuse(
                    call,
                    REFUSED_BUSY,
                    "the session ends as many transactions at once as it takes".to_owned(),
                );
                return;
            };
            match rollback_from_wire(rollback, namespace) {
                Ok(rollback) => self.commands.answer(call, slot, move |e| {
                    wire::routed_reply::Reply::RolledBack(wire::RoutedRolledBack {
                        error: e
                            .rollback(rollback)
                            .err()
                            .map(errors::encode)
                            .unwrap_or_default(),
                    })
                }),
                Err(status) => self
                    .commands
                    .refuse(call, "request", status.message().to_owned()),
            }
            return;
        }
        let command = match request.request {
            Some(R::Execute(statement)) => statement_from_wire(*statement, namespace)
                .map(|statement| Command::Execute(Box::new(statement))),
            Some(R::Begin(begin)) => begin_from_wire(begin, namespace).map(Command::Begin),
            Some(R::Commit(commit)) => commit_from_wire(commit, namespace).map(Command::Commit),
            Some(R::Operation(operation)) => actor_from_wire(operation.actor).and_then(|actor| {
                Ok(Command::Operation(
                    actor,
                    operation_call_from_wire(operation.call)?,
                ))
            }),
            Some(R::Credit(_) | R::Cancel(_) | R::Settled(_) | R::Rollback(_)) => return,
            None => Err(Status::invalid_argument(
                "a routed request names no command",
            )),
        };
        let command = match command {
            Ok(command) => command,
            Err(status) => {
                self.commands
                    .refuse(call, "request", status.message().to_owned());
                return;
            }
        };
        // A command that finds no slot free takes a waiting place, within its
        // time when it has a limit. One with no limit waits as long as its
        // ingress keeps it: a Cancel or the session's end stops the wait, so
        // no timer is not a probe. Only a full queue refuses it as busy. The
        // reader itself never waits: it would hold back the credits and
        // cancellations that free a slot.
        let until = command
            .deadline()
            .and_then(|left| std::time::Instant::now().checked_add(left));
        match self.slots.claim() {
            Some(Claim::Ready(slot)) => self.commands.run(call, command, slot, None, until),
            Some(Claim::Waiting(wait)) => self.commands.run_after(call, command, wait, until),
            None => self.commands.refuse(
                call,
                REFUSED_BUSY,
                "the member runs as many commands as it takes".to_owned(),
            ),
        }
    }
}

impl<E: CommandExecutor> SessionCommands<E> {
    fn refuse(&self, call: u64, reason: &str, message: String) {
        queue(
            &self.replies,
            call,
            wire::routed_reply::Reply::Refused(wire::RoutedRefusal {
                reason: reason.to_owned(),
                message,
            }),
        );
    }

    /// Register `call` as running, stopped by a Cancel naming it or the
    /// session's end: its cancel and its answer's credit. `None`, and the
    /// call refused, when a command of that number already runs.
    fn register(&self, call: u64) -> Option<(CancelFlag, Arc<Credit>)> {
        let mut running = self.running.lock();
        if running.contains_key(&call) {
            drop(running);
            self.refuse(
                call,
                "duplicate",
                format!("command {call} is already running on this session"),
            );
            return None;
        }
        let cancel = CancelFlag::new();
        let credit = Arc::new(Credit::new(self.limits.frames_ahead));
        running.insert(
            call,
            Running {
                cancel: cancel.clone(),
                credit: Arc::clone(&credit),
                turn: None,
                answered: false,
                settled: false,
            },
        );
        Some((cancel, credit))
    }

    /// Wait on the runtime for the slot `wait` gives until `until`, `call`
    /// registered meanwhile so a Cancel or the session's end stops the wait;
    /// then run `command` in it. A command that gets none is refused, saying
    /// why: it did not run.
    fn run_after(
        &self,
        call: u64,
        command: Command,
        wait: SlotWait,
        until: Option<std::time::Instant>,
    ) {
        let Some((cancel, credit)) = self.register(call) else {
            return;
        };
        let commands = self.clone();
        tokio::spawn(async move {
            let slot = wait.slot_unless(until, cancel.thrown()).await;
            match slot {
                Ok(slot) => commands.run(call, command, slot, Some((cancel, credit)), until),
                Err(failed) => {
                    commands.running.lock().remove(&call);
                    let (reason, message) = match failed.end() {
                        SlotWaitEnd::TimedOut => (
                            REFUSED_DEADLINE,
                            "its time ran out waiting for a command slot",
                        ),
                        SlotWaitEnd::Stopped => (
                            REFUSED_CANCELLED,
                            "it was cancelled waiting for a command slot",
                        ),
                        SlotWaitEnd::Closed => (REFUSED_BUSY, "the member takes no more commands"),
                    };
                    commands.refuse(call, reason, message.to_owned());
                }
            }
        });
    }

    /// Run `command` in `slot`. `registered` is `call`'s registration when
    /// it waited for the slot under it; `until` is the end of its time, the
    /// slot wait already spent from it.
    fn run(
        &self,
        call: u64,
        command: Command,
        slot: CommandSlot,
        registered: Option<(CancelFlag, Arc<Credit>)>,
        until: Option<std::time::Instant>,
    ) {
        // A statement, a begin and a commit stay registered while they run,
        // so a Cancel stops a commit still waiting its turn before it is
        // submitted and a begin before its transaction opens; the other
        // short commands are not stopped once they run.
        if !matches!(
            command,
            Command::Execute(_) | Command::Begin(_) | Command::Commit(_)
        ) && registered.is_some()
        {
            self.running.lock().remove(&call);
        }
        match command {
            Command::Execute(statement) => {
                let Some(registered) = registered.or_else(|| self.register(call)) else {
                    return;
                };
                // The end fixed on arrival goes to the executor as it is:
                // the slot wait, the runtime and the blocking pool all
                // spend from it, and nothing restarts it.
                self.execute(call, *statement, slot, registered, until);
            }
            Command::Begin(begin) => {
                // One registration from its arrival until its transaction
                // opens or it is refused: a Cancel, the session's end and
                // the deadline the begin carries stop it at any point before
                // the transaction opens, its wait for its bound included.
                let Some((cancel, _)) = registered.or_else(|| self.register(call)) else {
                    return;
                };
                let waiting = self.executor.prepare_begin(&begin, &cancel);
                let executor = Arc::clone(&self.executor);
                let replies = self.replies.clone();
                let running = Arc::clone(&self.running);
                tokio::spawn(async move {
                    let waited = match waiting {
                        Some(wait) => wait.await,
                        None => Ok(()),
                    };
                    let ran = tokio::task::spawn_blocking(move || {
                        let begun = waited.and_then(|()| executor.begin(begin, &cancel));
                        drop(slot);
                        running.lock().remove(&call);
                        queue(
                            &replies,
                            call,
                            wire::routed_reply::Reply::Begun(wire::RoutedBegun {
                                error: begun.err().map(errors::encode).unwrap_or_default(),
                            }),
                        );
                    })
                    .await;
                    if let Err(lost) = ran {
                        tracing::error!(%lost, "a routed begin's run was lost");
                    }
                });
            }
            Command::Commit(commit) => {
                let Some((cancel, _)) = registered.or_else(|| self.register(call)) else {
                    return;
                };
                // The end fixed on arrival goes to the executor as it is:
                // one allowance for the whole command, the slot wait and the
                // blocking pool spent from it.
                let running = Arc::clone(&self.running);
                self.answer(call, slot, move |e| {
                    let committed = e.commit(commit, &cancel, until);
                    running.lock().remove(&call);
                    wire::routed_reply::Reply::Committed(match committed {
                        Ok(receipt) => wire::RoutedCommitted {
                            commit_ts: receipt.commit_ts.as_raw(),
                            applied_index: receipt.applied_index.unwrap_or(0),
                            error: Vec::new(),
                        },
                        Err(err) => wire::RoutedCommitted {
                            error: errors::encode(err),
                            ..wire::RoutedCommitted::default()
                        },
                    })
                });
            }
            Command::Operation(actor, operation) => self.answer(call, slot, move |e| {
                wire::routed_reply::Reply::Operation(match e.operation(actor, operation) {
                    Ok(answer) => operation_answer_to_wire(answer),
                    Err(err) => wire::RoutedOperationAnswer {
                        answer: Some(wire::routed_operation_answer::Answer::Error(
                            errors::encode(err),
                        )),
                    },
                })
            }),
        }
    }

    /// Run a short command on the blocking pool and queue its one reply.
    /// The command holds `slot` until it is done.
    fn answer(
        &self,
        call: u64,
        slot: impl Send + 'static,
        run: impl FnOnce(&E) -> wire::routed_reply::Reply + Send + 'static,
    ) {
        let executor = Arc::clone(&self.executor);
        let replies = self.replies.clone();
        tokio::task::spawn_blocking(move || {
            let answer = run(&executor);
            // Free before the reply: an ingress that has its answer may send
            // the next command at once, and finds the slot free.
            drop(slot);
            queue(&replies, call, answer);
        });
    }

    /// Start `statement` on the blocking pool; its answer streams under
    /// `call`, registered with `cancel` and `credit`, and it holds `slot`
    /// until it ends. It ends by `until`, fixed when it arrived.
    fn execute(
        &self,
        call: u64,
        statement: RoutedStatement,
        slot: CommandSlot,
        (cancel, credit): (CancelFlag, Arc<Credit>),
        until: Option<std::time::Instant>,
    ) {
        // A statement of a transaction tells the ingress when it has its
        // place, at once and ahead of any frame, so the next command can
        // follow. Told twice, it is sent once. An autonomous statement waits
        // behind nothing and its answer says all there is.
        let admitted = if statement.transaction.is_some() {
            let told = Arc::new(AtomicBool::new(false));
            let replies = self.replies.clone();
            AdmissionSignal::new(move || {
                if !told.swap(true, Ordering::AcqRel) {
                    queue(
                        &replies,
                        call,
                        wire::routed_reply::Reply::Frame(frame(vec![Event::Admitted(
                            wire::Admitted {},
                        )])),
                    );
                }
            })
        } else {
            AdmissionSignal::new(|| {})
        };

        // A statement of a transaction whose answer does not reach the
        // ingress leaves its client unable to know what it did, and a
        // statement never runs twice: the transaction is aborted.
        let abandon = statement.transaction.map(|transaction| RoutedRollback {
            namespace: statement.namespace.clone(),
            actor: statement.actor.clone(),
            transaction,
            abandoned: true,
        });
        let executor = Arc::clone(&self.executor);
        let replies = self.replies.clone();
        // A transaction's statement answers its settlement on its own; no
        // other statement has one.
        let acknowledge = abandon.is_some().then(|| self.replies.clone());
        let running = Arc::clone(&self.running);
        let row_batch_bytes = self.limits.row_batch_bytes;
        // Admitted on the runtime first, where waiting for a fence or a
        // causal bound holds no thread; then run on the blocking pool.
        tokio::spawn(async move {
            let mut pending = Some(statement);
            let preparing = executor.prepare(&mut pending, &cancel, until);
            let prepared = match preparing {
                Some(preparing) => Some(preparing.await),
                None => None,
            };
            let ran = tokio::task::spawn_blocking(move || {
                let mut answer = AnswerWriter::new(Some(AnswerOut {
                    call,
                    replies,
                    credit,
                    row_batch_bytes,
                }));
                let result = match (prepared, pending) {
                    (Some(Ok(prepared)), _) => prepared.run(&admitted, &mut answer),
                    (Some(Err(refused)), _) => Err(refused),
                    (None, Some(statement)) => {
                        executor.execute(statement, &cancel, &admitted, &mut answer, until)
                    }
                    (None, None) => Err(DatabaseError::Other(
                        "the executor took the statement and admitted nothing".to_owned(),
                    )),
                };
                drop(admitted);
                // Free before the answer ends, as for a short command: the
                // last frame waits for no credit, so nothing runs past this
                // point but the rollback of an abandoned transaction, one per
                // statement that just gave its slot back.
                drop(slot);
                let (delivered, turn) = answer.finish(result);
                {
                    let mut calls = running.lock();
                    match (&acknowledge, delivered) {
                        // A transaction's statement whose answer ended there:
                        // the transaction's turn is held until the ingress
                        // says it delivered the answer whole. Said already,
                        // it passes on now; let go untaken, or the session
                        // gone, it is dropped, which abandons the transaction.
                        (Some(acknowledge), true) => match calls.get_mut(&call) {
                            Some(entry) if entry.settled => {
                                calls.remove(&call);
                                drop(calls);
                                queue(acknowledge, call, settlement(turn));
                            }
                            Some(entry) if !entry.cancel.is_cancelled() => {
                                entry.turn = turn;
                                entry.answered = true;
                            }
                            _ => {
                                calls.remove(&call);
                                drop(calls);
                                drop(turn);
                            }
                        },
                        // Not delivered, or no transaction's: a turn held is
                        // dropped, which abandons its transaction.
                        _ => {
                            calls.remove(&call);
                        }
                    }
                }
                if !delivered {
                    tracing::debug!("a routed statement's ingress left before its answer");
                    if let Some(rollback) = abandon {
                        // A transaction the failed statement already ended is
                        // refused here, which is the outcome wanted.
                        if let Err(err) = executor.rollback(rollback) {
                            tracing::debug!(%err, "abandoned transaction already ended");
                        }
                    }
                }
            })
            .await;
            if let Err(lost) = ran {
                tracing::error!(%lost, "a routed statement's run was lost");
            }
        });
    }
}

#[tonic::async_trait]
impl<E: CommandExecutor> CommandRoutingService for CommandRoutingHandler<E> {
    type SessionStream = ReplyStream;

    async fn session(
        &self,
        request: Request<tonic::Streaming<wire::RoutedRequest>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        check_codec(&request)?;
        let connection = request.extensions().get::<PeerConnectInfo>().cloned();
        let (replies, answers) = Replies::new(self.session_replies);
        let session = ServedSession {
            admit: self.admit,
            connection,
            slots: self.slots.session(),
            commands: SessionCommands {
                executor: Arc::clone(&self.executor),
                replies,
                running: RunningCalls::default(),
                limits: self.limits,
            },
        };
        tokio::spawn(session.run(request.into_inner()));
        Ok(Response::new(answers))
    }
}

/// Where the frames of one statement's answer go.
struct AnswerOut {
    call: u64,
    replies: Replies,
    credit: Arc<Credit>,
    /// The size a batch of rows grows to before it is sent.
    row_batch_bytes: usize,
}

/// Where a member puts the answer of a routed statement while the statement
/// runs: its columns, then its rows in batches sent as they fill. A batch
/// waits for the ingress's credit, so an ingress that reads slowly holds the
/// statement back rather than the answer piling up here.
/// Events go out together: the columns with the first batch, the last batch
/// with the end, so an answer that fits one batch is one message.
/// Called from the blocking pool.
pub struct AnswerWriter {
    /// `None` for an answer nobody reads.
    out: Option<AnswerOut>,
    /// Events ready and not sent yet.
    pending: Vec<Event>,
    batch: Vec<u8>,
    columns: bool,
    /// The ingress left: nothing more reaches it.
    gone: bool,
    /// A row that could not be encoded: the answer ends with this failure.
    broken: Option<String>,
    /// For a read: when its time runs out, a wait for the ingress's credit
    /// included.
    read_until: Option<std::time::Instant>,
    /// The read's time ran out while its answer waited for credit.
    out_of_time: bool,
    /// A statement of a transaction: its transaction's turn, which the
    /// answer holds until its ingress settles it.
    turn: Option<crate::db::StatementTurn>,
}

impl AnswerWriter {
    fn new(out: Option<AnswerOut>) -> Self {
        Self {
            out,
            pending: Vec::new(),
            batch: Vec::new(),
            columns: false,
            gone: false,
            broken: None,
            read_until: None,
            out_of_time: false,
            turn: None,
        }
    }

    /// The answer is a transaction statement's, holding `turn`: the commands
    /// behind the statement wait until the ingress settles the answer, and a
    /// transaction whose answer is not delivered is abandoned.
    pub(crate) fn hold(&mut self, turn: crate::db::StatementTurn) {
        self.turn = Some(turn);
    }

    /// The answer is a read's, which ends at `until`: its rows wait for the
    /// ingress's credit no longer than that, and an answer cut there ends
    /// with its deadline, not its statistics. A write's answer waits for as
    /// long as the ingress reads it, so its outcome reaches it whole.
    pub(crate) fn read_until(&mut self, until: Option<std::time::Instant>) {
        self.read_until = until;
    }

    /// An answer nobody reads, for a caller that runs an executor directly
    /// for its result alone: the statement stops at its first batch.
    pub fn unread() -> Self {
        Self::new(None)
    }

    /// Give the column names, once and before any row; later calls are
    /// ignored. `false` once nothing more is worth producing.
    pub fn columns(&mut self, names: &[String]) -> bool {
        if !self.columns {
            self.columns = true;
            self.pending.push(Event::Columns(wire::Columns {
                names: names.to_vec(),
            }));
        }
        self.wanted()
    }

    /// Add one row, its values in column order. `false` once nothing more is
    /// worth producing: the ingress left, or a row could not be sent.
    pub fn row(&mut self, row: &[Value]) -> bool {
        debug_assert!(
            self.columns,
            "a routed answer's rows come after its columns"
        );
        if !self.wanted() {
            return false;
        }
        if let Err(e) = rmp_serde::encode::write(&mut self.batch, row) {
            self.broken = Some(format!("a result row could not be encoded: {e}"));
            return false;
        }
        // An answer nobody reads stops at its first batch, whatever its size.
        let full = self
            .out
            .as_ref()
            .map_or(ROW_BATCH_BYTES, |out| out.row_batch_bytes);
        if self.batch.len() >= full {
            self.take_batch();
            self.send(true);
        }
        self.wanted()
    }

    fn wanted(&self) -> bool {
        !self.gone && self.broken.is_none() && !self.out_of_time
    }

    /// The rows written so far become one pending event.
    fn take_batch(&mut self) {
        if !self.batch.is_empty() {
            let batch = std::mem::take(&mut self.batch);
            self.pending.push(Event::Rows(batch));
        }
    }

    /// Send the pending events as one frame: once the ingress has room for
    /// it when `wait`, at once otherwise. Only the frame that ends an answer
    /// goes without waiting, so an answer has at most one frame past its
    /// credit.
    fn send(&mut self, wait: bool) {
        let events = std::mem::take(&mut self.pending);
        if self.gone {
            return;
        }
        let Some(out) = &self.out else {
            self.gone = true;
            return;
        };
        let room = if wait {
            match out.credit.take(self.read_until) {
                Room::Taken => true,
                Room::Closed => false,
                Room::OutOfTime => {
                    // Not gone: the ingress still reads, and the read's
                    // deadline goes to it in the answer's last frame.
                    self.out_of_time = true;
                    return;
                }
            }
        } else {
            out.credit.open()
        };
        if !room
            || out
                .replies
                .send(reply(
                    out.call,
                    wire::routed_reply::Reply::Frame(frame(events)),
                ))
                .is_err()
        {
            self.gone = true;
        }
    }

    /// End the answer with the statement's `result`: its statistics after
    /// the last rows, or its failure after the rows already written, which
    /// stay delivered. `false` when the ingress left before it had all of
    /// it. With it, the transaction turn the answer holds, for a statement
    /// of a transaction whose answer was delivered whole; any other is
    /// dropped here, which abandons its transaction.
    fn finish(
        mut self,
        result: Result<RoutedStats, DatabaseError>,
    ) -> (bool, Option<crate::db::StatementTurn>) {
        let turn = self.turn.take();
        // A broken answer is no answer: its ingress cannot know what the
        // statement did.
        let whole = self.broken.is_none();
        let delivered = self.end(result);
        (delivered, turn.filter(|_| delivered && whole))
    }

    /// [`Self::finish`] without the turn.
    fn end(mut self, result: Result<RoutedStats, DatabaseError>) -> bool {
        // A read cut short by its time is not a complete answer, whatever
        // its statement returned.
        let result = if self.out_of_time && result.is_ok() {
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Deadline,
            ))
        } else {
            result
        };
        if let Some(broken) = self.broken.take() {
            // What the statement did is not what the ingress is told: its
            // outcome is unknown there, as for any answer lost on the way.
            return match &self.out {
                Some(out) if !self.gone => out
                    .replies
                    .send(reply(out.call, wire::routed_reply::Reply::Broken(broken)))
                    .is_ok(),
                _ => false,
            };
        }
        match result {
            Ok(stats) => {
                self.columns(&[]);
                self.take_batch();
                self.pending.push(Event::End(stats_to_wire(stats)));
            }
            Err(err) => {
                self.take_batch();
                self.pending.push(Event::Error(errors::encode(err)));
            }
        }
        self.send(false);
        !self.gone
    }
}

fn frame(events: Vec<Event>) -> wire::RoutedStatementFrame {
    wire::RoutedStatementFrame {
        events: events
            .into_iter()
            .map(|event| wire::RoutedStatementEvent { event: Some(event) })
            .collect(),
    }
}

/// The ingress's side of routing: sends commands to one member and returns
/// its answers.
///
/// A command the member ran and refused returns the error it raised there.
/// A command the member refused before reading it returns
/// [`DatabaseError::PeerUnreachable`]: it did not run. Every other way the
/// answer can fail to arrive whole returns
/// [`DatabaseError::PeerOutcomeUnknown`]: it may have run.
#[derive(Debug, Clone)]
pub struct CommandRouter {
    member: u64,
    link: Arc<Link>,
}

/// The way to one member: the connection, and the session open on it.
struct Link {
    client: CommandRoutingServiceClient<Channel>,
    // no-std: spin::Mutex; taken once per command to find the session.
    session: parking_lot::Mutex<Option<Arc<Session>>>,
}

impl std::fmt::Debug for Link {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Link").finish_non_exhaustive()
    }
}

impl CommandRouter {
    /// A router over `channel`, a connection to `member`, the executing
    /// member. Its commands share one session on the connection, opened on
    /// the first and again after the one before was lost.
    pub fn new(member: u64, channel: Channel) -> Self {
        Self {
            member,
            link: Arc::new(Link {
                client: CommandRoutingServiceClient::new(channel)
                    .max_decoding_message_size(MAX_ROUTED_MESSAGE),
                session: parking_lot::Mutex::new(None),
            }),
        }
    }

    /// A router to `member`, over `node`'s connection to it: authenticated
    /// both ways like the rest of the traffic between members.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::PeerUnreachable`] when `node` has no peers, does not
    /// know where `member` is or what identity it proves, or cannot make a
    /// connection.
    pub fn to_member(node: &RaftNode, member: u64) -> Result<Self, DatabaseError> {
        let (_target, channel) = Self::member_channel(node, member)?;
        Ok(Self::new(member, channel))
    }

    /// Where `member` is, and `node`'s connection to it.
    ///
    /// # Errors
    ///
    /// As [`CommandRouter::to_member`].
    pub(crate) fn member_channel(
        node: &RaftNode,
        member: u64,
    ) -> Result<(coordinode_wire::peer::PeerTarget, Channel), DatabaseError> {
        let unreachable = |message: String| DatabaseError::PeerUnreachable { member, message };
        let (Some(target), Some(connections)) = (node.member_target(member), node.connections())
        else {
            return Err(unreachable(
                "this node does not know how to reach it".to_owned(),
            ));
        };
        let channel = connections
            .channel(&target)
            .map_err(|e| unreachable(e.to_string()))?;
        Ok((target, channel))
    }

    /// Send `request` on the session to the member and return the call its
    /// replies arrive on. A statement's or a commit's call is cancelled at
    /// the member if it is dropped before its answer ended.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::PeerUnreachable`] when the request could not be
    /// sent: it did not run.
    fn start(
        &self,
        request: wire::routed_request::Request,
        namespace: String,
        deadline: Option<Duration>,
    ) -> Result<Call, DatabaseError> {
        // A commit dropped before its answer is cancelled too: one still
        // waiting its turn at the member stops before submission; one past it
        // is not stopped by the Cancel, and its outcome stays resolvable. A
        // begin dropped while it waits for its causal bound stops too and
        // opens nothing.
        let statement = matches!(
            request,
            wire::routed_request::Request::Execute(_)
                | wire::routed_request::Request::Commit(_)
                | wire::routed_request::Request::Begin(_)
        );
        let session = {
            let mut slot = self.link.session.lock();
            match slot.as_ref() {
                Some(session) if session.alive() => Arc::clone(session),
                _ => {
                    let session = Session::open(self.link.client.clone(), self.member);
                    *slot = Some(Arc::clone(&session));
                    session
                }
            }
        };
        session.start(request, namespace, statement, deadline, self.member)
    }

    /// An answer this member cannot read: whatever the command did is
    /// unknown.
    fn unreadable(&self, message: String) -> DatabaseError {
        DatabaseError::PeerOutcomeUnknown {
            member: self.member,
            failure: PeerFailure::Protocol,
            message,
        }
    }

    /// The error `bytes` carry, read as the member's failure; empty bytes are
    /// no failure.
    fn failure(&self, bytes: &[u8]) -> Result<(), DatabaseError> {
        if bytes.is_empty() {
            return Ok(());
        }
        Err(errors::decode(bytes).unwrap_or_else(|e| self.unreadable(e)))
    }

    /// Run `statement` at the member and return its whole answer. `admitted`
    /// is told when the statement has its place there.
    ///
    /// # Errors
    ///
    /// What the statement failed with at the member, or how its answer was
    /// lost.
    pub async fn execute(
        &self,
        statement: RoutedStatement,
        admitted: &AdmissionSignal,
    ) -> Result<RoutedAnswer, DatabaseError> {
        self.execute_rows(statement, admitted)
            .await?
            .collect()
            .await
    }

    /// Run `statement` at the member and return its answer as rows read off
    /// the wire as they are asked for: the columns are known once this
    /// returns, and the member waits on its bounded queue for rows the caller
    /// has not taken, so a large answer is never held whole here.
    ///
    /// # Errors
    ///
    /// What the statement failed with at the member before its answer began,
    /// or how the call was lost.
    pub async fn execute_rows(
        &self,
        statement: RoutedStatement,
        admitted: &AdmissionSignal,
    ) -> Result<RoutedRows, DatabaseError> {
        let deadline = statement.deadline;
        let namespace = statement.namespace.clone();
        let owed = if statement.transaction.is_some() {
            Owed::Settlement
        } else {
            Owed::Nothing
        };
        let mut call = self.start(
            wire::routed_request::Request::Execute(Box::new(statement_to_wire(statement)?)),
            namespace,
            deadline,
        )?;
        call.owed = owed;
        // The answer opens with its columns, after the admission of a
        // transaction's statement and unless the statement failed. What
        // came in the same frame after them is the start of the rows.
        loop {
            let frame = match call.next().await? {
                wire::routed_reply::Reply::Frame(frame) => frame,
                _ => {
                    return Err(
                        self.unreadable("a statement answered as another command".to_owned())
                    );
                }
            };
            call.took(&frame);
            let mut events: std::collections::VecDeque<_> = frame.events.into();
            while let Some(event) = events.pop_front() {
                match event.event {
                    Some(Event::Admitted(_)) => admitted.admitted(),
                    Some(Event::Columns(columns)) => {
                        return Ok(RoutedRows {
                            router: self.clone(),
                            columns: columns.names,
                            call,
                            pending: events,
                            buffered: std::collections::VecDeque::new(),
                            stats: None,
                        });
                    }
                    Some(Event::Error(bytes)) => {
                        return Err(errors::decode(&bytes).unwrap_or_else(|e| self.unreadable(e)));
                    }
                    Some(Event::Rows(_) | Event::End(_)) => {
                        return Err(self.unreadable(
                            "the executing member sent rows before their columns".to_owned(),
                        ));
                    }
                    None => {}
                }
            }
        }
    }

    /// Send a short command and return its one reply.
    async fn short(
        &self,
        request: wire::routed_request::Request,
        namespace: String,
        deadline: Option<Duration>,
    ) -> Result<wire::routed_reply::Reply, DatabaseError> {
        let mut call = self.start(request, namespace, deadline)?;
        let reply = call.next().await?;
        call.ended();
        Ok(reply)
    }

    /// Open a transaction at the member, which must lead, under the ID the
    /// client drew.
    ///
    /// # Errors
    ///
    /// Why the member did not open it, or how its answer was lost.
    pub async fn begin(&self, begin: RoutedBegin) -> Result<(), DatabaseError> {
        let namespace = begin.namespace.clone();
        let deadline = begin
            .deadline
            .map(|until| until.saturating_duration_since(std::time::Instant::now()));
        match self
            .short(
                wire::routed_request::Request::Begin(begin_to_wire(begin)),
                namespace,
                deadline,
            )
            .await?
        {
            wire::routed_reply::Reply::Begun(begun) => self.failure(&begun.error),
            _ => Err(self.unreadable("a begin answered as another command".to_owned())),
        }
    }

    /// Commit a transaction at the leader.
    ///
    /// # Errors
    ///
    /// What the commit failed with, or how its answer was lost.
    pub async fn commit(&self, commit: RoutedCommit) -> Result<CommitReceipt, DatabaseError> {
        let deadline = commit.deadline;
        let namespace = commit.namespace.clone();
        let committed = match self
            .short(
                wire::routed_request::Request::Commit(commit_to_wire(commit)),
                namespace,
                deadline,
            )
            .await?
        {
            wire::routed_reply::Reply::Committed(committed) => committed,
            _ => return Err(self.unreadable("a commit answered as another command".to_owned())),
        };
        self.failure(&committed.error)?;
        Ok(CommitReceipt {
            commit_ts: Timestamp::from_raw(committed.commit_ts),
            applied_index: (committed.applied_index > 0).then_some(committed.applied_index),
        })
    }

    /// Roll back a transaction at the leader.
    ///
    /// # Errors
    ///
    /// Why the rollback was refused, or how its answer was lost.
    pub async fn rollback(&self, rollback: RoutedRollback) -> Result<(), DatabaseError> {
        let namespace = rollback.namespace.clone();
        match self
            .short(
                wire::routed_request::Request::Rollback(rollback_to_wire(rollback)),
                namespace,
                None,
            )
            .await?
        {
            wire::routed_reply::Reply::RolledBack(rolled_back) => self.failure(&rolled_back.error),
            _ => Err(self.unreadable("a rollback answered as another command".to_owned())),
        }
    }

    /// Carry out a call on operation records at the member, which must lead.
    ///
    /// # Errors
    ///
    /// Why the member refused it, or how its answer was lost.
    pub async fn operation(
        &self,
        actor: &ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, DatabaseError> {
        let answer = match self
            .short(
                wire::routed_request::Request::Operation(wire::RoutedOperation {
                    actor: Some(actor_to_wire(actor)),
                    call: Some(operation_call_to_wire(call)),
                }),
                // Operation records are the deployment's, of no namespace.
                String::new(),
                None,
            )
            .await?
        {
            wire::routed_reply::Reply::Operation(answer) => answer,
            _ => {
                return Err(
                    self.unreadable("an operation call answered as another command".to_owned())
                );
            }
        };
        if let Some(wire::routed_operation_answer::Answer::Error(bytes)) = &answer.answer {
            return Err(errors::decode(bytes).unwrap_or_else(|e| self.unreadable(e)));
        }
        operation_answer_from_wire(answer).map_err(|e| self.unreadable(e))
    }
}

/// What arrives for one call: a reply, or how the session was lost.
enum Arrival {
    Reply(wire::routed_reply::Reply),
    Lost(DatabaseError),
}

/// How a session ended for the calls still waiting on it.
enum Loss {
    /// It never opened: the member read none of its commands.
    NotOpened(String),
    /// It broke after it opened: a command in flight may have run.
    Broke(PeerFailure, String),
}

impl Loss {
    fn error(&self, member: u64) -> DatabaseError {
        match self {
            Self::NotOpened(message) => DatabaseError::PeerUnreachable {
                member,
                message: message.clone(),
            },
            Self::Broke(failure, message) => DatabaseError::PeerOutcomeUnknown {
                member,
                failure: *failure,
                message: message.clone(),
            },
        }
    }
}

/// The calls of a session waiting for replies, by number.
struct Waiting {
    /// The session can take no more calls: its stream ended or never opened.
    closed: bool,
    calls: rustc_hash::FxHashMap<u64, tokio::sync::mpsc::UnboundedSender<Arrival>>,
}

/// One session from this member, the ingress, to an executing member: the
/// stream every command routed there travels on.
struct Session {
    /// Commands, credits and cancellations for the stream. Unbounded on its
    /// own, and bounded by the callers: each waits for its command's reply,
    /// and a statement sends a credit only for a frame it took.
    requests: tokio::sync::mpsc::UnboundedSender<wire::RoutedRequest>,
    // no-std: spin::Mutex; taken once per command and once per reply.
    waiting: Arc<parking_lot::Mutex<Waiting>>,
    next: std::sync::atomic::AtomicU64,
}

impl Session {
    /// Open a session on `client` to `member`. The stream opens in the
    /// background; commands sent before it did wait in the queue.
    fn open(client: CommandRoutingServiceClient<Channel>, member: u64) -> Arc<Self> {
        let (requests, outbound) = tokio::sync::mpsc::unbounded_channel();
        let waiting = Arc::new(parking_lot::Mutex::new(Waiting {
            closed: false,
            calls: rustc_hash::FxHashMap::default(),
        }));
        tokio::spawn(Self::read(client, member, outbound, Arc::clone(&waiting)));
        Arc::new(Self {
            requests,
            waiting,
            next: std::sync::atomic::AtomicU64::new(1),
        })
    }

    fn alive(&self) -> bool {
        !self.waiting.lock().closed
    }

    /// Open the stream and hand each reply to the call it answers, until
    /// the stream ends; then every call still waiting learns how.
    async fn read(
        mut client: CommandRoutingServiceClient<Channel>,
        member: u64,
        outbound: tokio::sync::mpsc::UnboundedReceiver<wire::RoutedRequest>,
        waiting: Arc<parking_lot::Mutex<Waiting>>,
    ) {
        let mut request = Request::new(tokio_stream::wrappers::UnboundedReceiverStream::new(
            outbound,
        ));
        request
            .metadata_mut()
            .insert(CODEC_HEADER, MetadataValue::from(ERROR_CODEC_VERSION));
        let lost = match client.session(request).await {
            // The member answers the session's opening before it reads any
            // command, so a session that did not open ran none of them.
            Err(status) => Loss::NotOpened(status.message().to_owned()),
            Ok(response) => {
                let mut replies = response.into_inner();
                loop {
                    match replies.message().await {
                        Ok(Some(reply)) => {
                            let Some(answer) = reply.reply else {
                                continue;
                            };
                            if let Some(call) = waiting.lock().calls.get(&reply.call) {
                                // A call that stopped waiting dropped its
                                // receiver; its late reply goes nowhere.
                                if call.send(Arrival::Reply(answer)).is_err() {
                                    tracing::trace!(call = reply.call, "late routed reply");
                                }
                            }
                        }
                        Ok(None) => {
                            break Loss::Broke(
                                PeerFailure::Transport,
                                "the executing member ended the session".to_owned(),
                            );
                        }
                        Err(status) => {
                            break Loss::Broke(
                                match status.code() {
                                    Code::DeadlineExceeded | Code::Cancelled => {
                                        PeerFailure::Deadline
                                    }
                                    _ => PeerFailure::Transport,
                                },
                                status.message().to_owned(),
                            );
                        }
                    }
                }
            }
        };
        let calls = {
            let mut waiting = waiting.lock();
            waiting.closed = true;
            std::mem::take(&mut waiting.calls)
        };
        for (_, call) in calls {
            // A call that already stopped waiting needs no word.
            if call.send(Arrival::Lost(lost.error(member))).is_err() {
                tracing::trace!("a routed call left before its session was lost");
            }
        }
    }

    /// Number `request`, register its call and send it.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::PeerUnreachable`] when the session is over before
    /// the request was sent: it did not run.
    fn start(
        self: &Arc<Self>,
        request: wire::routed_request::Request,
        namespace: String,
        statement: bool,
        deadline: Option<Duration>,
        member: u64,
    ) -> Result<Call, DatabaseError> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (arrivals, replies) = tokio::sync::mpsc::unbounded_channel();
        {
            let mut waiting = self.waiting.lock();
            if waiting.closed {
                return Err(DatabaseError::PeerUnreachable {
                    member,
                    message: "the session to the member closed".to_owned(),
                });
            }
            waiting.calls.insert(id, arrivals);
        }
        let call = Call {
            session: Arc::clone(self),
            id,
            member,
            replies,
            deadline: deadline.map(|d| tokio::time::Instant::now() + d),
            open: statement,
            owed: Owed::Nothing,
        };
        self.requests
            .send(wire::RoutedRequest {
                call: id,
                request: Some(request),
                namespace,
            })
            .map_err(|_| DatabaseError::PeerUnreachable {
                member,
                message: "the session to the member closed".to_owned(),
            })?;
        Ok(call)
    }

    fn send(&self, call: u64, request: wire::routed_request::Request) {
        // A closed queue: the session is over, and the member stopped the
        // call with it.
        if self
            .requests
            .send(wire::RoutedRequest {
                call,
                request: Some(request),
                // Credit and cancel follow a call that named its namespace.
                namespace: String::new(),
            })
            .is_err()
        {
            tracing::trace!(call, "routing session closed");
        }
    }
}

/// One command's replies on a session.
struct Call {
    session: Arc<Session>,
    id: u64,
    member: u64,
    replies: tokio::sync::mpsc::UnboundedReceiver<Arrival>,
    deadline: Option<tokio::time::Instant>,
    /// A statement whose answer has not ended: leaving it cancels it at the
    /// member.
    open: bool,
    /// Where a transaction statement's settlement stands.
    owed: Owed,
}

/// What a call owes the member for a transaction statement's answer.
enum Owed {
    /// Nothing: a statement outside a transaction.
    Nothing,
    /// The settlement, not sent: the member holds the transaction's turn
    /// until it comes, so leaving the call without it, even after the
    /// answer's end, cancels it there and aborts the transaction.
    Settlement,
    /// Sent, and the member said the statement stands.
    Settled,
    /// Sent, and it ended without that word. It stays the answer: nothing
    /// is asked again, and leaving the call cancels nothing, the member
    /// having had the settlement.
    Failed(SettleFailure),
}

/// How a sent settlement ended without the member saying the statement
/// stands, kept to be read back the same way each time.
enum SettleFailure {
    /// The member's refusal, in its wire encoding as it arrived.
    Refused(Box<[u8]>),
    /// No word came: the statement's outcome is unknown.
    Unknown {
        failure: PeerFailure,
        message: String,
    },
}

impl Call {
    /// The next reply.
    ///
    /// # Errors
    ///
    /// The member refused the command ([`DatabaseError::PeerUnreachable`]:
    /// it did not run), or its answer broke, ran past the deadline, or was
    /// lost with the session ([`DatabaseError::PeerOutcomeUnknown`]).
    async fn next(&mut self) -> Result<wire::routed_reply::Reply, DatabaseError> {
        let arrival = match self.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, self.replies.recv())
                .await
                .map_err(|_| DatabaseError::PeerOutcomeUnknown {
                    member: self.member,
                    failure: PeerFailure::Deadline,
                    message: "the deadline passed before the member answered".to_owned(),
                })?,
            None => self.replies.recv().await,
        };
        match arrival {
            // A member out of slots answers as this one does when it is: the
            // command did not run, and runs once a slot frees.
            Some(Arrival::Reply(wire::routed_reply::Reply::Refused(refusal)))
                if refusal.reason == REFUSED_BUSY =>
            {
                self.open = false;
                Err(DatabaseError::MemberBusy)
            }
            // Its time ran out, or it was cancelled, while it waited there for
            // a slot: it did not run.
            Some(Arrival::Reply(wire::routed_reply::Reply::Refused(refusal)))
                if refusal.reason == REFUSED_DEADLINE =>
            {
                self.open = false;
                Err(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Deadline,
                ))
            }
            Some(Arrival::Reply(wire::routed_reply::Reply::Refused(refusal)))
                if refusal.reason == REFUSED_CANCELLED =>
            {
                self.open = false;
                Err(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Cancelled,
                ))
            }
            Some(Arrival::Reply(wire::routed_reply::Reply::Refused(refusal))) => {
                self.open = false;
                Err(DatabaseError::PeerUnreachable {
                    member: self.member,
                    message: format!("{}: {}", refusal.reason, refusal.message),
                })
            }
            Some(Arrival::Reply(wire::routed_reply::Reply::Broken(message))) => {
                self.open = false;
                Err(DatabaseError::PeerOutcomeUnknown {
                    member: self.member,
                    failure: PeerFailure::Transport,
                    message,
                })
            }
            Some(Arrival::Reply(reply)) => Ok(reply),
            Some(Arrival::Lost(lost)) => {
                self.open = false;
                Err(lost)
            }
            // The session dropped the call's sender without a word only when
            // it is over.
            None => Err(DatabaseError::PeerOutcomeUnknown {
                member: self.member,
                failure: PeerFailure::Transport,
                message: "the session to the member was lost".to_owned(),
            }),
        }
    }

    /// The caller took `frame` of the statement's answer: unless it ended
    /// the answer, the member may send one more. An admission travels
    /// outside the credit and returns none.
    fn took(&mut self, frame: &wire::RoutedStatementFrame) {
        let mut counted = false;
        for event in &frame.events {
            match event.event {
                Some(Event::End(_) | Event::Error(_)) => {
                    self.open = false;
                    return;
                }
                Some(Event::Admitted(_)) | None => {}
                Some(Event::Columns(_) | Event::Rows(_)) => counted = true,
            }
        }
        if counted {
            self.session
                .send(self.id, wire::routed_request::Request::Credit(1));
        }
    }

    /// The answer ended: nothing more arrives for the call.
    fn ended(&mut self) {
        self.open = false;
    }

    /// The whole answer, its end included, is here for the caller: a
    /// statement of a transaction passes its turn on at the member, which
    /// says whether the statement stands. Returns once it did; the answer is
    /// then the caller's. Within the statement's time and until `cancel` is
    /// thrown.
    ///
    /// # Errors
    ///
    /// Stopped before the settlement is sent, the statement's time or its
    /// cancel: the call is let go unsettled, which aborts the transaction
    /// there. The member's own failure: the statement does not stand. Any
    /// end after the settlement was sent leaves the statement's outcome
    /// unknown: the member may have passed its turn on, a commit may have
    /// followed, so nothing here says it was rolled back.
    async fn settle(&mut self, cancel: Option<&CancelFlag>) -> Result<(), DatabaseError> {
        match &self.owed {
            Owed::Nothing | Owed::Settled => return Ok(()),
            Owed::Failed(failure) => return Err(self.failure_of(failure)),
            Owed::Settlement => {}
        }
        if self.open {
            return Err(DatabaseError::Other(
                "a statement's answer is settled only once it is read to its end".to_owned(),
            ));
        }
        if self
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Deadline,
            ));
        }
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ));
        }
        self.session.send(
            self.id,
            wire::routed_request::Request::Settled(wire::RoutedSettled {}),
        );
        // Sent: whatever comes of it is the answer from now on, and leaving
        // the call no longer reads as letting it go untaken.
        match self.settlement_answer(cancel).await {
            Ok(()) => {
                self.owed = Owed::Settled;
                Ok(())
            }
            Err(kept) => {
                let failure = self.failure_of(&kept);
                self.owed = Owed::Failed(kept);
                Err(failure)
            }
        }
    }

    /// A kept settlement failure, read back as the error it was.
    fn failure_of(&self, kept: &SettleFailure) -> DatabaseError {
        let unknown = |failure, message| DatabaseError::PeerOutcomeUnknown {
            member: self.member,
            failure,
            message,
        };
        match kept {
            SettleFailure::Refused(bytes) => {
                errors::decode(bytes).unwrap_or_else(|e| unknown(PeerFailure::Protocol, e))
            }
            SettleFailure::Unknown { failure, message } => unknown(*failure, message.clone()),
        }
    }

    /// The member's word on a settlement just sent, within the call's time
    /// and until `cancel` is thrown.
    async fn settlement_answer(
        &mut self,
        cancel: Option<&CancelFlag>,
    ) -> Result<(), SettleFailure> {
        let answered = match cancel {
            Some(cancel) => tokio::select! {
                biased;
                () = cancel.thrown() => return Err(SettleFailure::Unknown {
                    failure: PeerFailure::Transport,
                    message: "the caller stopped waiting for the member's word on its settlement"
                        .to_owned(),
                }),
                answered = self.next() => answered,
            },
            None => self.next().await,
        };
        match answered {
            Ok(wire::routed_reply::Reply::Settled(settlement)) if settlement.error.is_empty() => {
                Ok(())
            }
            Ok(wire::routed_reply::Reply::Settled(settlement)) => {
                Err(SettleFailure::Refused(settlement.error.into_boxed_slice()))
            }
            Ok(_) => Err(SettleFailure::Unknown {
                failure: PeerFailure::Protocol,
                message: "a settlement answered as another command".to_owned(),
            }),
            // Sent: however the word was lost, the outcome is unknown.
            Err(DatabaseError::PeerOutcomeUnknown {
                failure, message, ..
            }) => Err(SettleFailure::Unknown { failure, message }),
            Err(lost) => Err(SettleFailure::Unknown {
                failure: PeerFailure::Transport,
                message: lost.to_string(),
            }),
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.session.waiting.lock().calls.remove(&self.id);
        // Before its end the Cancel stops the statement; after it, for an
        // answer of a transaction's statement never settled, it aborts the
        // transaction: the answer was not taken.
        if self.open || matches!(self.owed, Owed::Settlement) {
            self.session.send(
                self.id,
                wire::routed_request::Request::Cancel(wire::RoutedCancel {}),
            );
        }
    }
}

/// The rows of a statement another member runs, read off the wire as the
/// caller asks for them. At most one received batch is held here; the member
/// sends ahead only as many frames as the caller took, which holds it back.
pub struct RoutedRows {
    router: CommandRouter,
    columns: Vec<String>,
    call: Call,
    /// Events of a received frame not read yet.
    pending: std::collections::VecDeque<wire::RoutedStatementEvent>,
    buffered: std::collections::VecDeque<Vec<Value>>,
    stats: Option<RoutedStats>,
}

impl RoutedRows {
    /// The column names, in result order.
    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    /// The statement's statistics, known once every row was read; `None`
    /// before.
    pub fn stats(&self) -> Option<RoutedStats> {
        self.stats
    }

    /// Up to `max` more rows; none once they run out, when the statistics
    /// are known.
    ///
    /// # Errors
    ///
    /// How the rest of the answer was lost: a failure after rows were
    /// delivered leaves the statement's outcome to be resolved, never rerun.
    pub async fn next_rows(&mut self, max: usize) -> Result<Vec<Vec<Value>>, DatabaseError> {
        while self.buffered.is_empty() && self.stats.is_none() {
            let Some(event) = self.pending.pop_front() else {
                let frame = match self.call.next().await? {
                    wire::routed_reply::Reply::Frame(frame) => frame,
                    _ => {
                        return Err(self
                            .router
                            .unreadable("a statement answered as another command".to_owned()));
                    }
                };
                self.call.took(&frame);
                self.pending.extend(frame.events);
                continue;
            };
            match event.event {
                Some(Event::Rows(batch)) => {
                    let mut rows = Vec::new();
                    decode_rows(&batch, &mut rows).map_err(|e| self.router.unreadable(e))?;
                    self.buffered.extend(rows);
                }
                Some(Event::End(stats)) => self.stats = Some(stats_from_wire(stats)),
                Some(Event::Error(bytes)) => {
                    return Err(
                        errors::decode(&bytes).unwrap_or_else(|e| self.router.unreadable(e))
                    );
                }
                Some(Event::Admitted(_) | Event::Columns(_)) | None => {}
            }
        }
        let take = max.min(self.buffered.len());
        Ok(self.buffered.drain(..take).collect())
    }

    /// Every row and the end were read and go to the caller whole: a
    /// statement of a transaction passes its turn on at the member, and
    /// this returns once the member said the statement stands. Without it,
    /// the rows dropped after their end abort the transaction there. A
    /// statement outside a transaction owes nothing. Asked once: a later
    /// call gives the same result without asking the member again. Within
    /// the statement's time and until `cancel` is thrown.
    ///
    /// # Errors
    ///
    /// A transaction's answer not read to its end. The statement's time or
    /// `cancel` before the settlement went out: the transaction is aborted
    /// there. The member's failure: the statement does not stand. Any end
    /// after the settlement went out: the statement's outcome is unknown.
    pub async fn settle(&mut self, cancel: Option<&CancelFlag>) -> Result<(), DatabaseError> {
        let whole = self.stats.is_some() && self.buffered.is_empty();
        if !whole && matches!(self.call.owed, Owed::Settlement) {
            return Err(DatabaseError::Other(
                "a statement's answer is settled only once it is read to its end".to_owned(),
            ));
        }
        self.call.settle(cancel).await
    }

    /// Every remaining row and the statistics, as one answer.
    ///
    /// # Errors
    ///
    /// As [`RoutedRows::next_rows`].
    pub async fn collect(mut self) -> Result<RoutedAnswer, DatabaseError> {
        let mut rows = Vec::new();
        loop {
            let piece = self.next_rows(usize::MAX).await?;
            if piece.is_empty() {
                break;
            }
            rows.extend(piece);
        }
        // The whole answer is in hand and goes to the caller; a caller that
        // stops waiting drops this, as it drops any wait for the member.
        self.settle(None).await?;
        Ok(RoutedAnswer {
            columns: self.columns,
            rows,
            // Known: the rows ran out only once the statistics arrived.
            stats: self.stats.unwrap_or_default(),
        })
    }
}

/// Append the rows of one batch, a run of encoded rows, to `rows`.
fn decode_rows(batch: &[u8], rows: &mut Vec<Vec<Value>>) -> Result<(), String> {
    let mut cursor = Cursor::new(batch);
    while (cursor.position() as usize) < batch.len() {
        let row: Vec<Value> = rmp_serde::from_read(&mut cursor)
            .map_err(|e| format!("a routed row could not be decoded: {e}"))?;
        rows.push(row);
    }
    Ok(())
}

fn actor_to_wire(actor: &ActingContext) -> wire::ActingContext {
    wire::ActingContext {
        context: Some(match actor {
            ActingContext::Trusted => wire::acting_context::Context::Trusted(wire::Trusted {}),
            ActingContext::Principal(p) => {
                wire::acting_context::Context::Principal(wire::Principal {
                    subject: p.subject.to_string(),
                    trust_scope: p.trust_scope.to_string(),
                    namespace: p.namespace.to_string(),
                })
            }
        }),
    }
}

fn actor_from_wire(actor: Option<wire::ActingContext>) -> Result<ActingContext, Status> {
    match actor.and_then(|a| a.context) {
        Some(wire::acting_context::Context::Trusted(_)) => Ok(ActingContext::Trusted),
        Some(wire::acting_context::Context::Principal(p)) => {
            Ok(ActingContext::Principal(Principal {
                subject: p.subject.into(),
                trust_scope: p.trust_scope.into(),
                namespace: p.namespace.into(),
            }))
        }
        // A routed command always names who it acts for: a missing one is a
        // defect of the ingress, never a reason to act for nobody in
        // particular.
        None => Err(Status::invalid_argument(
            "a routed command must name who it acts for",
        )),
    }
}

fn transaction_id_from_wire(bytes: &[u8]) -> Result<TransactionId, Status> {
    TransactionId::from_bytes(bytes)
        .map_err(|e| Status::invalid_argument(format!("transaction_id: {e}")))
}

fn operation_from_wire(bytes: &[u8]) -> Result<Option<OperationDescriptor>, Status> {
    if bytes.is_empty() {
        return Ok(None);
    }
    OperationDescriptor::from_bytes(bytes)
        .map(Some)
        .ok_or_else(|| Status::invalid_argument("operation: malformed descriptor"))
}

fn deadline_from_wire(ms: u64) -> Option<Duration> {
    (ms > 0).then(|| Duration::from_millis(ms))
}

fn deadline_to_wire(deadline: Option<Duration>) -> u64 {
    // A deadline under a millisecond still has to stop the call: it is sent
    // as one, not as zero, which would mean none.
    deadline.map_or(0, |d| {
        u64::try_from(d.as_millis()).unwrap_or(u64::MAX).max(1)
    })
}

fn read_level_to_wire(level: Option<ReadConcernLevel>) -> u32 {
    match level {
        None => 0,
        Some(ReadConcernLevel::Local) => 1,
        Some(ReadConcernLevel::Majority) => 2,
        Some(ReadConcernLevel::Linearizable) => 3,
        Some(ReadConcernLevel::Snapshot) => 4,
    }
}

fn read_level_from_wire(level: u32) -> Result<Option<ReadConcernLevel>, Status> {
    Ok(match level {
        0 => None,
        1 => Some(ReadConcernLevel::Local),
        2 => Some(ReadConcernLevel::Majority),
        3 => Some(ReadConcernLevel::Linearizable),
        4 => Some(ReadConcernLevel::Snapshot),
        other => {
            return Err(Status::invalid_argument(format!(
                "read concern level {other} is not one this member knows"
            )));
        }
    })
}

fn write_concern_to_wire(concern: WriteConcern) -> wire::RoutedWriteConcern {
    let (acks, majority) = match concern.w {
        WriteAck::Acks(n) => (n, false),
        WriteAck::Majority => (0, true),
    };
    wire::RoutedWriteConcern {
        acks,
        majority,
        journal: match concern.journal {
            Journal::Journal => 1,
            Journal::Cache => 2,
            Journal::Memory => 3,
        },
        timeout_ms: concern.timeout_ms,
    }
}

fn write_concern_from_wire(concern: wire::RoutedWriteConcern) -> Result<WriteConcern, Status> {
    Ok(WriteConcern {
        w: if concern.majority {
            WriteAck::Majority
        } else {
            WriteAck::Acks(concern.acks)
        },
        journal: match concern.journal {
            1 => Journal::Journal,
            2 => Journal::Cache,
            3 => Journal::Memory,
            other => {
                return Err(Status::invalid_argument(format!(
                    "journal level {other} is not one this member knows"
                )));
            }
        },
        timeout_ms: concern.timeout_ms,
    })
}

fn vector_consistency_to_wire(mode: Option<VectorConsistencyMode>) -> u32 {
    match mode {
        None => 0,
        Some(VectorConsistencyMode::Current) => 1,
        Some(VectorConsistencyMode::Snapshot) => 2,
        Some(VectorConsistencyMode::Exact) => 3,
    }
}

fn vector_consistency_from_wire(mode: u32) -> Result<Option<VectorConsistencyMode>, Status> {
    Ok(match mode {
        0 => None,
        1 => Some(VectorConsistencyMode::Current),
        2 => Some(VectorConsistencyMode::Snapshot),
        3 => Some(VectorConsistencyMode::Exact),
        other => {
            return Err(Status::invalid_argument(format!(
                "vector consistency {other} is not one this member knows"
            )));
        }
    })
}

fn settings_to_wire(settings: RoutedSettings) -> wire::RoutedSettings {
    wire::RoutedSettings {
        read_concern_level: read_level_to_wire(settings.read_concern),
        after_ts: settings.after_ts.unwrap_or(0),
        after_position: settings.after_position.map(|p| wire::RoutedPosition {
            deployment: p.history.deployment.0.to_vec(),
            group: p.history.group.raw(),
            index: p.index,
        }),
        immediate: settings.readiness == Readiness::Immediate,
        at_timestamp: settings.at_timestamp.unwrap_or(0),
        write_concern: settings.write_concern.map(write_concern_to_wire),
        vector_consistency: vector_consistency_to_wire(settings.vector_consistency),
        vector_build_wait_ms: settings
            .vector_build_wait
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
        query_memory_limit: settings.query_memory_limit,
        read_preference: settings.read_preference.map_or(0, |p| match p {
            ReadPreference::Primary => 1,
            ReadPreference::PrimaryPreferred => 2,
            ReadPreference::Secondary => 3,
            ReadPreference::SecondaryPreferred => 4,
            ReadPreference::Nearest => 5,
        }),
    }
}

fn settings_from_wire(settings: Option<wire::RoutedSettings>) -> Result<RoutedSettings, Status> {
    let Some(settings) = settings else {
        return Ok(RoutedSettings::default());
    };
    Ok(RoutedSettings {
        read_concern: read_level_from_wire(settings.read_concern_level)?,
        after_ts: (settings.after_ts > 0).then_some(settings.after_ts),
        after_position: settings
            .after_position
            .map(|p| {
                let deployment = <[u8; 16]>::try_from(p.deployment.as_slice()).map_err(|_| {
                    Status::invalid_argument("a causal position names a deployment of 16 bytes")
                })?;
                Ok::<_, Status>(HistoryPosition {
                    history: HistoryId {
                        deployment: DeploymentId(deployment),
                        group: coordinode_core::group::GroupId(p.group),
                    },
                    index: p.index,
                })
            })
            .transpose()?,
        readiness: if settings.immediate {
            Readiness::Immediate
        } else {
            Readiness::Await
        },
        at_timestamp: (settings.at_timestamp > 0).then_some(settings.at_timestamp),
        write_concern: settings
            .write_concern
            .map(write_concern_from_wire)
            .transpose()?,
        vector_consistency: vector_consistency_from_wire(settings.vector_consistency)?,
        vector_build_wait: settings.vector_build_wait_ms.map(Duration::from_millis),
        query_memory_limit: settings.query_memory_limit,
        read_preference: match settings.read_preference {
            0 => None,
            1 => Some(ReadPreference::Primary),
            2 => Some(ReadPreference::PrimaryPreferred),
            3 => Some(ReadPreference::Secondary),
            4 => Some(ReadPreference::SecondaryPreferred),
            5 => Some(ReadPreference::Nearest),
            other => {
                return Err(Status::invalid_argument(format!(
                    "read preference {other} is not one this member knows"
                )));
            }
        },
    })
}

fn statement_to_wire(statement: RoutedStatement) -> Result<wire::RoutedStatement, DatabaseError> {
    Ok(wire::RoutedStatement {
        actor: Some(actor_to_wire(&statement.actor)),
        query: statement.query,
        parameters: if statement.params.is_empty() {
            Vec::new()
        } else {
            rmp_serde::to_vec(&statement.params).map_err(|e| {
                DatabaseError::Semantic(format!("parameters could not be encoded: {e}"))
            })?
        },
        settings: Some(settings_to_wire(statement.settings)),
        transaction_id: statement
            .transaction
            .map(|id| id.to_bytes().to_vec())
            .unwrap_or_default(),
        operation: statement
            .operation
            .map(|o| o.to_bytes())
            .unwrap_or_default(),
        deadline_ms: deadline_to_wire(statement.deadline),
        source: statement.source.map(|s| wire::SourceLocation {
            file: s.file,
            line: s.line,
            function: s.function,
            app: s.app,
            version: s.version,
        }),
        start: statement.start.map(start_to_wire),
        for_update: statement.for_update,
    })
}

fn start_to_wire(start: TransactionStart) -> wire::RoutedStart {
    wire::RoutedStart {
        settings: Some(settings_to_wire(RoutedSettings {
            read_concern: start.read_concern,
            write_concern: start.write_concern,
            after_ts: start.after_ts,
            readiness: start.readiness,
            ..RoutedSettings::default()
        })),
        timeout_outcome: timeout_outcome_to_wire(start.timeout_outcome),
        operation: start.operation.map(|o| o.to_bytes()).unwrap_or_default(),
    }
}

fn start_from_wire(start: wire::RoutedStart) -> Result<TransactionStart, Status> {
    let settings = settings_from_wire(start.settings)?;
    Ok(TransactionStart {
        read_concern: settings.read_concern,
        write_concern: settings.write_concern,
        timeout_outcome: timeout_outcome_from_wire(start.timeout_outcome)?,
        operation: operation_from_wire(&start.operation)?,
        after_ts: settings.after_ts,
        readiness: settings.readiness,
    })
}

fn timeout_outcome_to_wire(outcome: Option<TimeoutOutcome>) -> u32 {
    match outcome {
        None => 0,
        Some(TimeoutOutcome::Rollback) => 1,
        Some(TimeoutOutcome::Commit) => 2,
    }
}

fn timeout_outcome_from_wire(outcome: u32) -> Result<Option<TimeoutOutcome>, Status> {
    match outcome {
        0 => Ok(None),
        1 => Ok(Some(TimeoutOutcome::Rollback)),
        2 => Ok(Some(TimeoutOutcome::Commit)),
        other => Err(Status::invalid_argument(format!(
            "timeout outcome {other} is not one this member knows"
        ))),
    }
}

/// The namespace a routed command names, which a data command must: one
/// without is refused rather than run in some namespace of the member's.
fn namespace_from_wire(namespace: String) -> Result<String, Status> {
    if namespace.is_empty() {
        return Err(Status::invalid_argument(
            "a routed command names no namespace",
        ));
    }
    Ok(namespace)
}

fn statement_from_wire(
    statement: wire::RoutedStatement,
    namespace: String,
) -> Result<RoutedStatement, Status> {
    Ok(RoutedStatement {
        namespace: namespace_from_wire(namespace)?,
        actor: actor_from_wire(statement.actor)?,
        params: if statement.parameters.is_empty() {
            HashMap::new()
        } else {
            rmp_serde::from_slice(&statement.parameters)
                .map_err(|e| Status::invalid_argument(format!("parameters: {e}")))?
        },
        query: statement.query,
        settings: settings_from_wire(statement.settings)?,
        transaction: if statement.transaction_id.is_empty() {
            None
        } else {
            Some(transaction_id_from_wire(&statement.transaction_id)?)
        },
        operation: operation_from_wire(&statement.operation)?,
        deadline: deadline_from_wire(statement.deadline_ms),
        source: statement.source.map(|s| SourceContext {
            file: s.file,
            line: s.line,
            function: s.function,
            app: s.app,
            version: s.version,
        }),
        start: statement.start.map(start_from_wire).transpose()?,
        for_update: statement.for_update,
    })
}

fn stats_to_wire(stats: RoutedStats) -> wire::RoutedStats {
    wire::RoutedStats {
        nodes_created: stats.nodes_created,
        nodes_deleted: stats.nodes_deleted,
        edges_created: stats.edges_created,
        edges_deleted: stats.edges_deleted,
        properties_set: stats.properties_set,
        applied_index: stats.applied_index,
        commit_ts: stats.commit_ts,
        read_index: stats.read_index,
        read_as_of_ts: stats.read_as_of_ts,
        read_ts: stats.read_ts,
        served_by_leader: stats.served_by_leader,
    }
}

fn stats_from_wire(stats: wire::RoutedStats) -> RoutedStats {
    RoutedStats {
        nodes_created: stats.nodes_created,
        nodes_deleted: stats.nodes_deleted,
        edges_created: stats.edges_created,
        edges_deleted: stats.edges_deleted,
        properties_set: stats.properties_set,
        applied_index: stats.applied_index,
        commit_ts: stats.commit_ts,
        read_index: stats.read_index,
        read_as_of_ts: stats.read_as_of_ts,
        read_ts: stats.read_ts,
        served_by_leader: stats.served_by_leader,
    }
}

fn begin_to_wire(begin: RoutedBegin) -> wire::RoutedBegin {
    wire::RoutedBegin {
        transaction_id: begin.transaction.to_bytes().to_vec(),
        actor: Some(actor_to_wire(&begin.actor)),
        settings: Some(settings_to_wire(RoutedSettings {
            read_concern: begin.read_concern,
            write_concern: begin.write_concern,
            after_ts: begin.after_ts,
            readiness: begin.readiness,
            ..RoutedSettings::default()
        })),
        timeout_outcome: timeout_outcome_to_wire(begin.timeout_outcome),
        operation: begin.operation.map(|o| o.to_bytes()).unwrap_or_default(),
        deadline_ms: deadline_to_wire(
            begin
                .deadline
                .map(|until| until.saturating_duration_since(std::time::Instant::now())),
        ),
    }
}

fn begin_from_wire(begin: wire::RoutedBegin, namespace: String) -> Result<RoutedBegin, Status> {
    let settings = settings_from_wire(begin.settings)?;
    Ok(RoutedBegin {
        namespace: namespace_from_wire(namespace)?,
        transaction: transaction_id_from_wire(&begin.transaction_id)?,
        actor: actor_from_wire(begin.actor)?,
        read_concern: settings.read_concern,
        write_concern: settings.write_concern,
        timeout_outcome: timeout_outcome_from_wire(begin.timeout_outcome)?,
        operation: operation_from_wire(&begin.operation)?,
        after_ts: settings.after_ts,
        readiness: settings.readiness,
        // A deadline past what the clock can represent ends no sooner than
        // none does.
        deadline: deadline_from_wire(begin.deadline_ms)
            .and_then(|left| std::time::Instant::now().checked_add(left)),
    })
}

fn commit_to_wire(commit: RoutedCommit) -> wire::RoutedCommit {
    wire::RoutedCommit {
        actor: Some(actor_to_wire(&commit.actor)),
        transaction_id: commit.transaction.to_bytes().to_vec(),
        operation: commit.operation.map(|o| o.to_bytes()).unwrap_or_default(),
        deadline_ms: deadline_to_wire(commit.deadline),
        expect: commit
            .expect
            .iter()
            .map(|e| wire::RoutedExpectation {
                node_id: e.node.as_raw(),
                version: e.version,
            })
            .collect(),
        overlap_wait_ms: deadline_to_wire(commit.overlap_wait),
    }
}

fn commit_from_wire(commit: wire::RoutedCommit, namespace: String) -> Result<RoutedCommit, Status> {
    Ok(RoutedCommit {
        namespace: namespace_from_wire(namespace)?,
        actor: actor_from_wire(commit.actor)?,
        transaction: transaction_id_from_wire(&commit.transaction_id)?,
        operation: operation_from_wire(&commit.operation)?,
        deadline: deadline_from_wire(commit.deadline_ms),
        expect: commit
            .expect
            .into_iter()
            .map(|e| ExpectedVersion {
                node: NodeId::from_raw(e.node_id),
                version: e.version,
            })
            .collect(),
        overlap_wait: deadline_from_wire(commit.overlap_wait_ms),
    })
}

fn rollback_to_wire(rollback: RoutedRollback) -> wire::RoutedRollback {
    wire::RoutedRollback {
        actor: Some(actor_to_wire(&rollback.actor)),
        transaction_id: rollback.transaction.to_bytes().to_vec(),
        abandoned: rollback.abandoned,
    }
}

fn rollback_from_wire(
    rollback: wire::RoutedRollback,
    namespace: String,
) -> Result<RoutedRollback, Status> {
    Ok(RoutedRollback {
        namespace: namespace_from_wire(namespace)?,
        actor: actor_from_wire(rollback.actor)?,
        transaction: transaction_id_from_wire(&rollback.transaction_id)?,
        abandoned: rollback.abandoned,
    })
}

fn descriptor_from_wire(field: &str, bytes: &[u8]) -> Result<OperationDescriptor, Status> {
    OperationDescriptor::from_bytes(bytes)
        .ok_or_else(|| Status::invalid_argument(format!("{field}: malformed descriptor")))
}

fn operation_call_to_wire(call: RoutedOperationCall) -> wire::routed_operation::Call {
    use wire::routed_operation::Call;
    match call {
        RoutedOperationCall::Enroll(issuer) => Call::Enroll(issuer.0.to_vec()),
        RoutedOperationCall::Resolve(descriptor, resolve) => Call::Resolve(wire::RoutedResolve {
            operation: descriptor.to_bytes(),
            exclude: resolve == Resolve::Exclude,
        }),
        RoutedOperationCall::Acknowledge(descriptors) => {
            Call::Acknowledge(wire::RoutedOperations {
                operations: descriptors
                    .iter()
                    .map(OperationDescriptor::to_bytes)
                    .collect(),
            })
        }
        RoutedOperationCall::Retire(below) => Call::Retire(below.to_bytes()),
    }
}

fn operation_call_from_wire(
    call: Option<wire::routed_operation::Call>,
) -> Result<RoutedOperationCall, Status> {
    use wire::routed_operation::Call;
    Ok(match call {
        Some(Call::Enroll(issuer)) => RoutedOperationCall::Enroll(IssuerId(
            <[u8; 16]>::try_from(issuer.as_slice())
                .map_err(|_| Status::invalid_argument("enroll: an issuer is 16 bytes"))?,
        )),
        Some(Call::Resolve(resolve)) => RoutedOperationCall::Resolve(
            descriptor_from_wire("resolve.operation", &resolve.operation)?,
            if resolve.exclude {
                Resolve::Exclude
            } else {
                Resolve::Lookup
            },
        ),
        Some(Call::Acknowledge(acknowledge)) => RoutedOperationCall::Acknowledge(
            acknowledge
                .operations
                .iter()
                .map(|bytes| descriptor_from_wire("acknowledge.operations", bytes))
                .collect::<Result<_, _>>()?,
        ),
        Some(Call::Retire(below)) => {
            RoutedOperationCall::Retire(descriptor_from_wire("retire", &below)?)
        }
        None => {
            return Err(Status::invalid_argument(
                "an operation call names what to do",
            ));
        }
    })
}

fn operation_answer_to_wire(answer: RoutedOperationAnswer) -> wire::RoutedOperationAnswer {
    use wire::routed_operation_answer::Answer;
    let answer = match answer {
        RoutedOperationAnswer::Enrolled {
            incarnation,
            next_sequence,
            deployment,
        } => Answer::Enrolled(wire::RoutedEnrolled {
            incarnation,
            next_sequence,
            deployment: deployment.as_bytes().to_vec(),
        }),
        RoutedOperationAnswer::Outcome(outcome) => {
            Answer::Outcome(errors::outcome_to_wire(outcome))
        }
        RoutedOperationAnswer::Done => Answer::Done(wire::RoutedDone {}),
    };
    wire::RoutedOperationAnswer {
        answer: Some(answer),
    }
}

/// The answer to an operation call that succeeded.
///
/// # Errors
///
/// What makes it unreadable; an answer carrying an error is read before.
fn operation_answer_from_wire(
    answer: wire::RoutedOperationAnswer,
) -> Result<RoutedOperationAnswer, String> {
    use wire::routed_operation_answer::Answer;
    Ok(match answer.answer {
        Some(Answer::Enrolled(enrolled)) => RoutedOperationAnswer::Enrolled {
            incarnation: enrolled.incarnation,
            next_sequence: enrolled.next_sequence,
            deployment: DeploymentId::from_slice(&enrolled.deployment)
                .ok_or("the leader answered a malformed deployment")?,
        },
        Some(Answer::Outcome(outcome)) => {
            RoutedOperationAnswer::Outcome(errors::outcome_from_wire(&outcome)?)
        }
        Some(Answer::Done(_)) => RoutedOperationAnswer::Done,
        Some(Answer::Error(_)) | None => return Err("the leader answered nothing".to_owned()),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
