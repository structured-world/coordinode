//! Multiplexed session core.
//!
//! Transport- and dialect-agnostic machinery for a long-lived multiplexed
//! session: concurrent dispatch of requests, a single outbound event writer,
//! and request-id correlation (with cursors and an interactive-transaction
//! sub-thread layered on as they land). The core consumes neutral
//! [`SessionOp`]s and produces neutral [`SessionEvent`]s, so a gRPC binding and
//! a pgwire binding drive the same machinery. The core never sees a wire frame
//! or a query dialect: mapping a protocol's frames to and from the neutral
//! types is the binding's job.

mod engine;
mod registry;
mod session;
mod slots;
mod types;

pub use engine::{
    BeginReady, BeginStep, CommitWait, CursorEngine, EngineError, InTransaction, Opening,
    PreparedStatement, Preparing, QueryCursor, Ready, StatementCall, TransactionStart,
};
pub use registry::SessionRegistry;
pub use session::{InOp, OutEvent, Session, SessionHost, SessionManager};
pub use slots::{
    Claim, CommandSlot, CommandSlots, EndingSlot, SessionSlots, SlotCount, SlotWait, SlotWaitEnd,
    SlotWaitFailed, TurnPlace, TurnRefused,
};
pub use types::{
    ConnectionSettings, ConnectionState, ErrorCode, Failure, SessionEvent, SessionOp, SessionStats,
    StatementSource,
};
