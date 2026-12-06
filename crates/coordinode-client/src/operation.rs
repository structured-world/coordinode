//! Client operation identity: number writes so each takes effect at most once
//! however it is retried, and learn how a write stands after a lost reply.
//!
//! An [`Issuer`] is one logical client, enrolled once per incarnation with
//! [`crate::CoordinodeClient::enroll_issuer`] and resumed after a restart with
//! [`crate::CoordinodeClient::resume_issuer`]. It allocates an
//! [`OperationRef`] per write without a round trip. Each allocation first hands
//! the issuer's next state to its [`OperationStore`], so a restarted client
//! never reuses a number; a caller that must survive its own crash also keeps
//! the reference it is about to send (an outbox) before sending it.
//!
//! A write whose answer is lost fails with
//! [`ClientError::OutcomeUnknown`] carrying
//! its reference; [`crate::CoordinodeClient::resolve_operation`] tells, on any
//! connection, whether it committed. The reference is never replaced by a new
//! one for the same work while its outcome is unknown.

use std::fmt;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::ClientError;
use crate::proto::operation as wire;

/// A reference to one client operation: what a write carries and what
/// resolves its outcome later, on any connection and to any member.
///
/// Persist it with [`OperationRef::to_bytes`] before sending the write when
/// recovery after the process ends is required.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperationRef {
    issuer: [u8; 16],
    incarnation: u64,
    sequence: u64,
    deployment: [u8; 16],
}

/// Bytes in [`OperationRef::to_bytes`].
const REF_BYTES: usize = 48;

impl OperationRef {
    /// The logical client that issued it.
    pub fn issuer(&self) -> [u8; 16] {
        self.issuer
    }

    /// The issuer's incarnation the number belongs to.
    pub fn incarnation(&self) -> u64 {
        self.incarnation
    }

    /// The operation's number within its incarnation.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// The deployment that enrolled the incarnation.
    pub fn deployment(&self) -> [u8; 16] {
        self.deployment
    }

    /// A fixed-size encoding to persist, read back with
    /// [`OperationRef::from_bytes`].
    pub fn to_bytes(&self) -> [u8; REF_BYTES] {
        let mut out = [0u8; REF_BYTES];
        out[..16].copy_from_slice(&self.issuer);
        out[16..24].copy_from_slice(&self.incarnation.to_be_bytes());
        out[24..32].copy_from_slice(&self.sequence.to_be_bytes());
        out[32..].copy_from_slice(&self.deployment);
        out
    }

    /// The reference [`OperationRef::to_bytes`] encoded.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidArgument`] when `bytes` is not 48 long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClientError> {
        let bytes: &[u8; REF_BYTES] = bytes.try_into().map_err(|_| {
            ClientError::InvalidArgument(format!(
                "an operation reference is {REF_BYTES} bytes, not {}",
                bytes.len()
            ))
        })?;
        let (issuer, rest) = bytes.split_at(16);
        let (incarnation, rest) = rest.split_at(8);
        let (sequence, deployment) = rest.split_at(8);
        Ok(Self {
            issuer: array16(issuer)?,
            incarnation: u64::from_be_bytes(array8(incarnation)),
            sequence: u64::from_be_bytes(array8(sequence)),
            deployment: array16(deployment)?,
        })
    }

    pub(crate) fn to_proto(self) -> wire::OperationRef {
        wire::OperationRef {
            issuer: self.issuer.to_vec(),
            incarnation: self.incarnation,
            sequence: self.sequence,
            deployment: self.deployment.to_vec(),
        }
    }
}

impl fmt::Display for OperationRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}#{}",
            hex(&self.issuer),
            self.incarnation,
            self.sequence
        )
    }
}

/// How a client operation stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationOutcome {
    /// An attempt committed at `commit_ts`; nothing else of it takes effect.
    Committed {
        /// The commit timestamp, as a write's causal token reports it.
        commit_ts: u64,
    },
    /// Proven never to take effect.
    Aborted,
    /// Nothing is recorded of it: an attempt may still be on its way. Not
    /// proof that it was never sent; resolving with `exclude` gives one.
    Unknown,
    /// Its outcome was released (acknowledged or retired); no attempt of it
    /// is admitted again, and the outcome is no longer known.
    Retired,
}

impl OperationOutcome {
    pub(crate) fn from_proto(response: &wire::ResolveOperationResponse) -> Self {
        match wire::OperationState::try_from(response.state) {
            Ok(wire::OperationState::Committed) => Self::Committed {
                commit_ts: response.commit_ts,
            },
            Ok(wire::OperationState::Aborted) => Self::Aborted,
            Ok(wire::OperationState::Retired) => Self::Retired,
            _ => Self::Unknown,
        }
    }
}

/// What an issuer must remember across a restart to keep numbering without
/// reusing a number: hand it to [`crate::CoordinodeClient::resume_issuer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IssuerState {
    /// The logical client.
    pub issuer: [u8; 16],
    /// The incarnation it numbers in.
    pub incarnation: u64,
    /// The next number it allocates.
    pub next_sequence: u64,
    /// The deployment that enrolled the incarnation.
    pub deployment: [u8; 16],
}

/// Where an issuer keeps its state before each allocation is used.
///
/// [`OperationStore::persist`] runs before [`Issuer::allocate`] returns the
/// reference, under the issuer's lock, with the state that already counts the
/// returned number: once it succeeds, a restart resumes past that number.
/// A failure refuses the allocation, and nothing is sent.
pub trait OperationStore: Send + Sync {
    /// Durably record `state`.
    ///
    /// # Errors
    ///
    /// The state could not be recorded; the message is returned to the
    /// caller in [`ClientError::Persistence`].
    fn persist(&self, state: &IssuerState) -> Result<(), String>;
}

/// One logical client numbering its writes.
///
/// Shared by reference: allocations from several tasks never repeat a
/// number. Numbers are an identity, not an execution order.
pub struct Issuer {
    // no-std: spin::Mutex; held for one increment and the store's persist.
    state: Mutex<IssuerState>,
    store: Option<Arc<dyn OperationStore>>,
}

impl fmt::Debug for Issuer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Issuer")
            .field("state", &*self.state.lock())
            .field("persisted", &self.store.is_some())
            .finish()
    }
}

impl Issuer {
    pub(crate) fn new(state: IssuerState, store: Option<Arc<dyn OperationStore>>) -> Self {
        Self {
            state: Mutex::new(state),
            store,
        }
    }

    /// The issuer's state now: what a restart resumes from.
    pub fn state(&self) -> IssuerState {
        *self.state.lock()
    }

    /// The next operation reference, its number recorded through the
    /// issuer's store first.
    ///
    /// # Errors
    ///
    /// [`ClientError::Persistence`] when the store refuses; the number is
    /// then not used, and the next allocation retries it.
    pub fn allocate(&self) -> Result<OperationRef, ClientError> {
        let mut state = self.state.lock();
        let sequence = state.next_sequence;
        let next = IssuerState {
            next_sequence: sequence.checked_add(1).ok_or_else(|| {
                ClientError::InvalidArgument("the incarnation's numbers are spent".into())
            })?,
            ..*state
        };
        if let Some(store) = &self.store {
            store.persist(&next).map_err(ClientError::Persistence)?;
        }
        *state = next;
        Ok(OperationRef {
            issuer: next.issuer,
            incarnation: next.incarnation,
            sequence,
            deployment: next.deployment,
        })
    }
}

pub(crate) fn array16(bytes: &[u8]) -> Result<[u8; 16], ClientError> {
    bytes.try_into().map_err(|_| {
        ClientError::UnexpectedAnswer(format!("{} bytes where 16 were expected", bytes.len()))
    })
}

fn array8(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out.copy_from_slice(bytes);
    out
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 0xf)]));
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
