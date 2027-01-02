//! The room a log's coming writes take under its endpoint's hard limit.
//!
//! A log that meets the limit inside an append cannot refuse the entry any
//! more: consensus has taken it, and the member stops. So whoever hands the
//! log a write reserves its room first, and is refused there while refusing
//! still costs nothing.
//!
//! What a write takes is not its own bytes. The active segment is charged
//! ahead of its writer ([`allocation_ahead`]), so most writes land in space
//! already charged, and one that uses it up, or starts a segment, takes far
//! more than it holds. The log therefore keeps one account of all it was
//! promised: how much further its files' charge grows once every coming write
//! is in it, held as one admission. A write adds to it only what the charge
//! does not cover yet, and leaves it once it is in a segment, whose charge
//! has it from then on.

use std::collections::VecDeque;
use std::sync::Arc;

use coordinode_core::txn::proposal::ProposalId;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::engine::footprint::{Admission, Admit, FileCharge, Footprint, allocation_ahead};
use crate::error::StorageResult;
use crate::oplog::segment::{FOOTER_SIZE, HEADER_SIZE};

/// A write coming to the log, as it is told apart from the others: what
/// reserves its room, before it has a place in the log, and the log that
/// takes it name it the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogWrite {
    /// A proposal, whichever entry carries it.
    Proposal(ProposalId),
    /// An entry carrying no proposal, by its index.
    Entry(u64),
}

/// Where a log ends: the term and index of its last entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogPosition {
    /// The term the entry was appended in.
    pub term: u64,
    /// The entry's index.
    pub index: u64,
}

/// Bytes and entries on their way to the segments.
#[derive(Debug, Clone, Copy, Default)]
struct Coming {
    bytes: u64,
    entries: u64,
}

/// The segment being appended to.
struct Active {
    /// The bytes of its entries.
    bytes: u64,
    entries: u32,
    charge: Arc<FileCharge>,
}

struct State {
    active: Option<Active>,
    last: Option<LogPosition>,
    /// The writes reserved and not taken by the log yet, each with the holds
    /// it was reserved under and the most bytes it takes. A proposal tried
    /// again, or an entry sent again, is reserved once per attempt: each may
    /// put a copy in the log.
    owed: FxHashMap<LogWrite, SmallVec<[(u64, u64); 1]>>,
    /// The reserved writes the log took and has not written yet, in log
    /// order: each one's index and the most bytes it takes.
    queued: VecDeque<(u64, u64)>,
    /// `owed` and `queued` together.
    coming: Coming,
    /// The holds whose entries replace a part of the log: the log seals its
    /// active segment to cut it, and they start another.
    cuts: SmallVec<[u64; 1]>,
    /// The next hold's number.
    next: u64,
    /// What the files' charge grows by once everything coming is written.
    held: Admission,
}

/// The room of one log ([module](self)). Its lock is taken for sums alone,
/// never across a write: a reservation does not wait for the log's writer.
pub struct LogRoom {
    footprint: Arc<Footprint>,
    /// A segment holding this many entry bytes takes no further entry.
    max_bytes: u64,
    /// A segment holding this many entries takes no further one.
    max_entries: u32,
    // no-std: spin::Mutex
    state: parking_lot::Mutex<State>,
}

impl std::fmt::Debug for LogRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock();
        f.debug_struct("LogRoom")
            .field("coming", &state.coming)
            .field("held", &state.held)
            .finish_non_exhaustive()
    }
}

impl LogRoom {
    /// The room of a log without an active segment on the endpoint of
    /// `footprint`, whose segments rotate at `max_bytes` or `max_entries`.
    pub(crate) fn new(footprint: Arc<Footprint>, max_bytes: u64, max_entries: u32) -> Arc<Self> {
        let held = footprint.nothing_admitted_to_log();
        Arc::new(Self {
            footprint,
            max_bytes: max_bytes.max(1),
            max_entries: max_entries.max(1),
            state: parking_lot::Mutex::new(State {
                active: None,
                last: None,
                owed: FxHashMap::default(),
                queued: VecDeque::new(),
                coming: Coming::default(),
                cuts: SmallVec::new(),
                next: 0,
                held,
            }),
        })
    }

    /// The endpoint the log's segments are charged to.
    pub(crate) fn footprint(&self) -> &Arc<Footprint> {
        &self.footprint
    }

    /// Where the log ends, everything it took counted.
    pub fn last(&self) -> Option<LogPosition> {
        self.state.lock().last
    }

    /// Reserve, as a write of `class`, the room `writes` take, each given
    /// with the most bytes its record takes in a segment. `cuts` says they
    /// replace entries the log holds. The room is held until the log has
    /// written them, or the hold drops for those it never took.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`](crate::error::StorageError::CapacityExhausted)
    /// when the log cannot grow by them.
    pub(crate) fn reserve(
        self: &Arc<Self>,
        writes: &[(LogWrite, u64)],
        class: Admit,
        cuts: bool,
    ) -> StorageResult<LogHold> {
        let mut state = self.state.lock();
        let mut coming = state.coming;
        for &(_, bytes) in writes {
            // Bounded by the bytes of the requests in memory.
            coming.bytes += bytes;
            coming.entries += 1;
        }
        let growth = self.growth(
            state.active.as_ref(),
            coming,
            state.cuts.len() + usize::from(cuts),
        );
        // Nothing more is asked for what is held already; a client write is
        // judged even then, so none is let in past the client ceiling.
        // Floored at zero on purpose: the answer to that is "nothing more".
        let more = growth.saturating_sub(state.held.bytes());
        let admitted = self.footprint.admit_to_log(more, class)?;
        state.held.join(admitted);
        let id = state.next;
        state.next += 1;
        for &(write, bytes) in writes {
            state.owed.entry(write).or_default().push((id, bytes));
        }
        if cuts {
            state.cuts.push(id);
        }
        state.coming = coming;
        Ok(LogHold {
            room: Arc::clone(self),
            id,
            writes: writes.iter().map(|&(write, _)| write).collect(),
        })
    }

    /// What the charge of the log's files grows by, at its highest, while
    /// `coming` is written after what `active` holds, `cuts` of it each
    /// starting a segment of its own.
    fn growth(&self, active: Option<&Active>, coming: Coming, cuts: usize) -> u64 {
        if coming.entries == 0 {
            return 0;
        }
        // Every sum below is of bytes the endpoint can hold.
        let appending = |len: u64| self.footprint.allocation(len) + allocation_ahead(len);
        let (bytes, entries, charged) = active.map_or((0, 0, 0), |active| {
            (
                active.bytes,
                u64::from(active.entries),
                active.charge.bytes(),
            )
        });
        let framed = |bytes: u64| HEADER_SIZE + bytes + FOOTER_SIZE;
        let (max_bytes, max_entries) = (self.max_bytes, u64::from(self.max_entries));
        if cuts == 0 && bytes + coming.bytes <= max_bytes && entries + coming.entries <= max_entries
        {
            // All of it goes to one segment. Floored at zero on purpose: a
            // segment charged past that already grows by nothing.
            return appending(framed(bytes + coming.bytes)).saturating_sub(charged);
        }
        // Past a rotation. A segment starts on an entry, so no more of them
        // start than entries come, however far one entry runs past the
        // threshold; and one after the next starts only once the one before
        // it was filled by what is coming. The active one is still to get
        // its footer.
        let filled = coming.bytes / max_bytes + coming.entries / max_entries;
        let started = (1 + cuts as u64 + filled).min(coming.entries);
        let segments = started + u64::from(active.is_some());
        // The bytes land once; each segment adds its header, its footer and a
        // part of an allocation unit; the active one is charged further ahead
        // before it is sealed, and one new segment at a time is charged
        // ahead. What sealing gives back is not counted on: the file system
        // may keep it allocated.
        let ahead = |bytes: u64| allocation_ahead(framed(bytes));
        coming.bytes
            + segments * (framed(0) + self.footprint.allocation(1))
            + (ahead(bytes + coming.bytes) - ahead(bytes))
            + ahead(coming.bytes)
    }

    /// The log took the entry at `position`, carrying `writes`, to write it
    /// next.
    pub fn taken(&self, position: LogPosition, writes: impl Iterator<Item = LogWrite>) {
        let mut state = self.state.lock();
        for write in writes {
            // One copy enters the log, under the oldest attempt's hold. None
            // was reserved for the log's own entries.
            let Some(holds) = state.owed.get_mut(&write) else {
                continue;
            };
            let (_, bytes) = holds.remove(0);
            if holds.is_empty() {
                state.owed.remove(&write);
            }
            state.queued.push_back((position.index, bytes));
        }
        state.last = Some(position);
    }

    /// The entries through index `through` are in the segments, the active
    /// one holding `bytes` in `entries` charged by `charge`.
    pub(crate) fn written(&self, through: u64, bytes: u64, entries: u32, charge: &Arc<FileCharge>) {
        let mut state = self.state.lock();
        state.active = Some(Active {
            bytes,
            entries,
            charge: Arc::clone(charge),
        });
        while let Some(&(index, bytes)) = state.queued.front()
            && index <= through
        {
            state.queued.pop_front();
            state.coming.bytes -= bytes;
            state.coming.entries -= 1;
        }
        self.settle(&mut state);
    }

    /// The last entry the log took and has not written yet.
    pub fn unwritten_through(&self) -> Option<u64> {
        self.state.lock().queued.back().map(|&(index, _)| index)
    }

    /// The active segment is sealed; the next entry starts another.
    pub(crate) fn sealed(&self) {
        let mut state = self.state.lock();
        state.active = None;
        self.settle(&mut state);
    }

    /// The log ends at `last` now, cut back or started anew there.
    pub fn ends_at(&self, last: Option<LogPosition>) {
        let mut state = self.state.lock();
        state.last = last;
        state.cuts.clear();
        self.settle(&mut state);
    }

    /// Hold what is still coming and no more. Growth nobody reserved, after
    /// a segment sealed out of turn, takes room when there is some: the
    /// writes it is for are let in already.
    fn settle(&self, state: &mut State) {
        let growth = self.growth(state.active.as_ref(), state.coming, state.cuts.len());
        let held = state.held.bytes();
        if growth <= held {
            state.held.give_back(held - growth);
        } else if let Ok(more) = self.footprint.admit_to_log(growth - held, Admit::Recovery) {
            state.held.join(more);
        }
    }
}

/// The room of the writes reserved together, held until it drops for those
/// the log has not taken by then.
#[must_use = "the room is given back when the hold drops"]
pub(crate) struct LogHold {
    room: Arc<LogRoom>,
    id: u64,
    writes: SmallVec<[LogWrite; 1]>,
}

impl std::fmt::Debug for LogHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogHold")
            .field("id", &self.id)
            .field("writes", &self.writes)
            .finish_non_exhaustive()
    }
}

impl Drop for LogHold {
    fn drop(&mut self) {
        let mut state = self.room.state.lock();
        let state = &mut *state;
        for write in &self.writes {
            let Some(holds) = state.owed.get_mut(write) else {
                continue;
            };
            let Some(at) = holds.iter().position(|&(id, _)| id == self.id) else {
                continue;
            };
            let (_, bytes) = holds.remove(at);
            if holds.is_empty() {
                state.owed.remove(write);
            }
            state.coming.bytes -= bytes;
            state.coming.entries -= 1;
        }
        state.cuts.retain(|id| *id != self.id);
        self.room.settle(state);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests;
