//! The member's slots for running commands, whichever way they arrive: sent
//! by this member's own clients on a session or a single call, or routed here
//! by another member. A command holds one of the member's slots, and one of
//! its session's when it has a session, from before it runs until it ends,
//! a wait for a causal bound included.
//!
//! A command that finds no slot free takes a waiting place instead and waits
//! for one on the runtime, holding no thread; slots go to waiters in the
//! order they began to wait. Waiting places are bounded too, member-wide and
//! per session: a command that finds none is refused before anything of it
//! runs, so the caller can retry it. A session's reader never waits for a
//! slot itself: it would hold back the cancellations and acknowledgements
//! that free one.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// A number of slots a member or a session can have: from one to
/// [`SlotCount::MAX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotCount(NonZeroUsize);

impl SlotCount {
    /// The most slots there can be.
    pub const MAX: usize = Semaphore::MAX_PERMITS;

    /// `n` slots; `None` for none, or for more than [`Self::MAX`].
    pub const fn new(n: usize) -> Option<Self> {
        if n > Self::MAX {
            return None;
        }
        match NonZeroUsize::new(n) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// How many.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// The slots one member runs commands in, shared by every way commands reach
/// it. Cheap to clone: the member's slots are shared.
#[derive(Debug, Clone)]
pub struct CommandSlots {
    member: Arc<Semaphore>,
    /// The member's places for commands waiting for a slot.
    waiting: Arc<Semaphore>,
    session_commands: SlotCount,
}

impl CommandSlots {
    /// Slots for `commands` commands at once on the member, at most
    /// `session_commands` of one session, and places for `waiting` more to
    /// wait for one (none when zero), at most `session_commands` of them of
    /// one session.
    pub fn new(commands: SlotCount, session_commands: SlotCount, waiting: usize) -> Self {
        Self {
            member: Arc::new(Semaphore::new(commands.get())),
            waiting: Arc::new(Semaphore::new(waiting.min(Semaphore::MAX_PERMITS))),
            session_commands,
        }
    }

    /// The slots of one new session: its own, within the member's.
    pub fn session(&self) -> SessionSlots {
        SessionSlots {
            member: Arc::clone(&self.member),
            member_waiting: Arc::clone(&self.waiting),
            session: Arc::new(Semaphore::new(self.session_commands.get())),
            waiting: Arc::new(Semaphore::new(self.session_commands.get())),
            endings: Arc::new(Semaphore::new(self.session_commands.get())),
        }
    }

    /// A slot for a command that has no session (a single call), when the
    /// member has one free; a caller that cannot wait takes this.
    pub fn take(&self) -> Option<CommandSlot> {
        Some(CommandSlot {
            _member: Arc::clone(&self.member).try_acquire_owned().ok()?,
            _session: None,
        })
    }

    /// A slot for a command that has no session, or a place to wait for one
    /// when none is free; `None` when the member's waiting places are taken
    /// too, and the command is refused.
    pub fn claim(&self) -> Option<Claim> {
        if let Some(slot) = self.take() {
            return Some(Claim::Ready(slot));
        }
        if self.member.is_closed() {
            return None;
        }
        Some(Claim::Waiting(SlotWait {
            _places: (Arc::clone(&self.waiting).try_acquire_owned().ok()?, None),
            member: Arc::clone(&self.member),
            session: SessionStage::None,
        }))
    }

    /// The member's slots free now.
    pub fn available(&self) -> usize {
        self.member.available_permits()
    }

    /// The member's places free now for commands to wait for a slot. Reading
    /// it takes none, unlike [`Self::claim`].
    pub fn waiting_places_free(&self) -> usize {
        self.waiting.available_permits()
    }

    /// Take no more commands: every later [`Self::take`] and session take
    /// is refused, from every way commands reach the member, while the
    /// commands holding a slot run to their end. A member that stops closes
    /// its slots before it stops its consensus. Rollbacks, which hold no
    /// member slot, still run.
    pub fn close(&self) {
        self.member.close();
    }
}

/// The slots of one session: at most its own number of commands at once, and
/// each also one of the member's.
#[derive(Debug, Clone)]
pub struct SessionSlots {
    member: Arc<Semaphore>,
    member_waiting: Arc<Semaphore>,
    session: Arc<Semaphore>,
    /// The session's places for commands waiting for a slot.
    waiting: Arc<Semaphore>,
    /// The session's slots for commands that only end work.
    endings: Arc<Semaphore>,
}

impl SessionSlots {
    /// A slot for one more command of the session, when the member and the
    /// session both have one free; a caller that cannot wait takes this.
    pub fn take(&self) -> Option<CommandSlot> {
        // The session's first: a session at its own bound takes nothing of
        // the member's on the way to being refused.
        let session = Arc::clone(&self.session).try_acquire_owned().ok()?;
        let member = Arc::clone(&self.member).try_acquire_owned().ok()?;
        Some(CommandSlot {
            _member: member,
            _session: Some(session),
        })
    }

    /// A slot for one more command of the session, or a place to wait for
    /// one when the member or the session has none free; `None` when the
    /// member's or the session's waiting places are taken too, and the
    /// command is refused.
    pub fn claim(&self) -> Option<Claim> {
        if self.member.is_closed() {
            return None;
        }
        self.claim_with(&mut None)
    }

    /// A slot, or a place to wait for one in the session's waiting place
    /// `place` holds, or else a fresh one; `place` is taken only when the
    /// command waits.
    fn claim_with(&self, place: &mut Option<OwnedSemaphorePermit>) -> Option<Claim> {
        let stage = match Arc::clone(&self.session).try_acquire_owned() {
            Ok(session) => match Arc::clone(&self.member).try_acquire_owned() {
                Ok(member) => {
                    return Some(Claim::Ready(CommandSlot {
                        _member: member,
                        _session: Some(session),
                    }));
                }
                // The session's slot is kept: only the member's is waited
                // for.
                Err(_) => SessionStage::Held(session),
            },
            Err(_) => SessionStage::Pending(Arc::clone(&self.session)),
        };
        let member = Arc::clone(&self.member_waiting).try_acquire_owned().ok()?;
        let mine = match place.take() {
            Some(mine) => mine,
            None => Arc::clone(&self.waiting).try_acquire_owned().ok()?,
        };
        Some(Claim::Waiting(SlotWait {
            _places: (member, Some(mine)),
            member: Arc::clone(&self.member),
            session: stage,
        }))
    }

    /// A place among the session's commands waiting for an earlier one of
    /// their transaction: such a command claims its slot only once that one
    /// has its place ([`TurnPlace::claim`]), so a slot never sits with a
    /// command waiting for its turn. `None` when the session's waiting
    /// places are taken.
    pub fn turn_place(&self) -> Option<TurnPlace> {
        if self.member.is_closed() {
            return None;
        }
        Some(TurnPlace {
            place: Arc::clone(&self.waiting).try_acquire_owned().ok()?,
            slots: self.clone(),
        })
    }

    /// A slot for a command that only ends work, a rollback: none of the
    /// member's, so a member busy with other commands still runs it, and at
    /// most the session's number of them at once.
    pub fn take_ending(&self) -> Option<EndingSlot> {
        Some(EndingSlot {
            _permit: Arc::clone(&self.endings).try_acquire_owned().ok()?,
        })
    }
}

/// A slot a command that only ends work holds until it ends; dropping it
/// frees it.
#[derive(Debug)]
pub struct EndingSlot {
    _permit: OwnedSemaphorePermit,
}

/// A slot a command holds until it ends; dropping it frees it.
#[derive(Debug)]
pub struct CommandSlot {
    _member: OwnedSemaphorePermit,
    _session: Option<OwnedSemaphorePermit>,
}

/// A session's command waiting for an earlier one of its transaction, before
/// it claims a slot: it holds one of the session's waiting places and
/// nothing of the member's. Dropping it gives the place up.
#[derive(Debug)]
pub struct TurnPlace {
    place: OwnedSemaphorePermit,
    slots: SessionSlots,
}

impl TurnPlace {
    /// Claim the slot now that the command has its turn, as
    /// [`SessionSlots::claim`] does, its session's waiting place kept while
    /// it waits.
    ///
    /// # Errors
    ///
    /// [`TurnRefused`] when the member closed its slots or its waiting
    /// places are taken: the command is refused.
    pub fn claim(self) -> Result<Claim, TurnRefused> {
        let Self { place, slots } = self;
        let mut place = Some(place);
        if !slots.member.is_closed()
            && let Some(claim) = slots.claim_with(&mut place)
        {
            return Ok(claim);
        }
        Err(TurnRefused { _place: place })
    }
}

/// A command refused its slot at its turn, keeping its place among its
/// session's waiting commands until this is dropped, so a command still to
/// answer its refusal counts against its session.
#[derive(Debug)]
pub struct TurnRefused {
    _place: Option<OwnedSemaphorePermit>,
}

/// What a command claiming a slot was given.
#[derive(Debug)]
pub enum Claim {
    /// A slot, free at once.
    Ready(CommandSlot),
    /// A place to wait for one.
    Waiting(SlotWait),
}

impl Claim {
    /// The slot, waiting for it until `until` when the claim is a place to
    /// wait. Dropping the future gives the place up.
    ///
    /// # Errors
    ///
    /// [`SlotWaitFailed`] when no slot came in time or the member closed its
    /// slots: the command did not run.
    pub async fn slot(self, until: Option<Instant>) -> Result<CommandSlot, SlotWaitFailed> {
        match self {
            Self::Ready(slot) => Ok(slot),
            Self::Waiting(wait) => wait.slot(until).await,
        }
    }
}

/// A command's place among those waiting for a slot: what it holds while it
/// waits, a thread not among it. Dropping it gives the place up.
#[derive(Debug)]
pub struct SlotWait {
    /// The member's waiting place and, for a session's command, the
    /// session's; given back once the slot is taken or the wait ends.
    _places: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
    member: Arc<Semaphore>,
    session: SessionStage,
}

/// Where a waiting command stands with its session's slots.
#[derive(Debug)]
enum SessionStage {
    /// It has no session.
    None,
    /// It holds its session's slot and waits only for the member's.
    Held(OwnedSemaphorePermit),
    /// It waits for its session's slot, then the member's.
    Pending(Arc<Semaphore>),
}

impl SlotWait {
    /// Wait for the slot until `until`, or for good when `None`. Slots go to
    /// waiters in the order they began to wait; dropping the future gives
    /// the place up and takes nothing.
    ///
    /// # Errors
    ///
    /// [`SlotWaitFailed`] when no slot came in time or the member closed its
    /// slots: the command did not run. It keeps the command's place among
    /// its session's waiting commands until it is dropped, so a command
    /// still to answer its failure counts against its session.
    pub async fn slot(self, until: Option<Instant>) -> Result<CommandSlot, SlotWaitFailed> {
        self.slot_unless(until, std::future::pending()).await
    }

    /// [`Self::slot`], ended as [`SlotWaitEnd::Stopped`] once `stop`
    /// completes first.
    ///
    /// # Errors
    ///
    /// As [`Self::slot`], and [`SlotWaitEnd::Stopped`].
    pub async fn slot_unless(
        self,
        until: Option<Instant>,
        stop: impl std::future::Future<Output = ()>,
    ) -> Result<CommandSlot, SlotWaitFailed> {
        let Self {
            _places: (member_place, session_place),
            member,
            session,
        } = self;
        let wait = async move {
            let session = match session {
                SessionStage::None => None,
                SessionStage::Held(permit) => Some(permit),
                SessionStage::Pending(slots) => Some(
                    slots
                        .acquire_owned()
                        .await
                        .map_err(|_| SlotWaitEnd::Closed)?,
                ),
            };
            let member = member
                .acquire_owned()
                .await
                .map_err(|_| SlotWaitEnd::Closed)?;
            Ok(CommandSlot {
                _member: member,
                _session: session,
            })
        };
        let timed = async move {
            match until {
                Some(until) => tokio::time::timeout_at(until.into(), wait)
                    .await
                    .unwrap_or(Err(SlotWaitEnd::TimedOut)),
                None => wait.await,
            }
        };
        let slot = tokio::select! {
            biased;
            () = stop => Err(SlotWaitEnd::Stopped),
            slot = timed => slot,
        };
        drop(member_place);
        slot.map_err(|end| SlotWaitFailed {
            end,
            _place: session_place,
        })
    }
}

/// A command that waited for a slot and did not get one: why, and its place
/// among its session's waiting commands, kept until this is dropped.
#[derive(Debug, thiserror::Error)]
#[error("{end}")]
pub struct SlotWaitFailed {
    end: SlotWaitEnd,
    _place: Option<OwnedSemaphorePermit>,
}

impl SlotWaitFailed {
    /// Why it did not get one.
    pub fn end(&self) -> SlotWaitEnd {
        self.end
    }
}

/// Why a command waiting for a slot did not get one. Either way it did not
/// run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SlotWaitEnd {
    /// Its time ran out first.
    #[error("no command slot came free within the statement's time")]
    TimedOut,
    /// The member stopped taking commands.
    #[error("the member takes no more commands")]
    Closed,
    /// The caller stopped waiting: the command was cancelled.
    #[error("the command was cancelled while it waited for a command slot")]
    Stopped,
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
