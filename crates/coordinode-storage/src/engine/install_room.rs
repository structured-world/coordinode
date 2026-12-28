//! The room replacing the store's trees with received ones takes.
//!
//! Trees are replaced one after another, each new one written beside the
//! tree it replaces, whose files go once it is in. So a replacement needs
//! room for the growth it reaches at its worst moment, not for the whole
//! copy. The figure is an estimate that holds nothing: other work may take
//! the room before the replacement gets to it, and the check on every byte
//! a file grows by stays the guarantee.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use lsm_tree::AbstractTree as _;

use crate::engine::core::Deployment;
use crate::engine::footprint::{Admit, Footprint, Lack};
use crate::engine::partition::Partition;
use crate::engine::scope::TreeId;
use crate::engine::space::SpaceGuard;
use crate::error::StorageResult;

/// The least room a replacement is taken to need, whatever its trees hold:
/// the records and manifests it writes beside them. What client writes leave
/// of a limit at least, so a store that takes writes has it.
const LEAST: u64 = crate::engine::footprint::OVER_LIMIT_ALLOWANCE;

/// The room a replacement of trees needs ([`Deployment::room_to_replace`]).
#[derive(Debug)]
pub struct InstallRoom {
    /// By endpoint with a hard limit.
    endpoints: smallvec::SmallVec<[(Arc<Footprint>, u64); 2]>,
    /// On the disk, whatever the limits.
    disk: u64,
}

impl InstallRoom {
    /// Whether the store has this room now.
    #[must_use]
    pub fn fits(&self, space: &SpaceGuard) -> bool {
        !space.is_paused_by_free_space()
            && space.available_bytes() >= self.disk
            && self
                .endpoints
                .iter()
                .all(|(footprint, need)| footprint.growth_room() >= *need)
    }

    /// The endpoint shortest of room, with the bytes it needs and has free;
    /// `None` when no hard limit applies.
    pub fn tightest(&self) -> Option<(&str, u64, u64)> {
        self.endpoints
            .iter()
            .map(|(footprint, need)| (footprint.id(), *need, footprint.growth_room()))
            .min_by_key(|&(_, need, free)| i128::from(free) - i128::from(need))
    }
}

impl Lack {
    /// Whether the room an attempt lacked is there now, so that the same
    /// attempt gets further. Of the disk, which does not say what was
    /// missing, only that writes are not paused for lack of it.
    #[must_use]
    pub fn is_over(&self, space: &SpaceGuard) -> bool {
        !space.is_paused_by_free_space()
            && match self {
                Self::Endpoint {
                    footprint,
                    need,
                    beside,
                } => Self::room(footprint, *beside) >= *need,
                Self::Disk => true,
            }
    }

    /// The room on `footprint` work refused `beside` admitted writes, or by
    /// the files alone, has now.
    #[must_use]
    pub fn room(footprint: &Footprint, beside: Option<Admit>) -> u64 {
        beside.map_or_else(
            || footprint.growth_room(),
            |class| footprint.admission_room(class),
        )
    }
}

/// How far a sequence of replacements outgrows what was there, at its worst.
#[derive(Debug, Default, Clone, Copy)]
struct Growth {
    written: u64,
    freed: u64,
    peak: u64,
}

impl Growth {
    /// `new` bytes are written, then the `held` ones they replace go.
    fn replace(&mut self, new: u64, held: u64) {
        self.written += new;
        if self.written > self.freed {
            self.peak = self.peak.max(self.written - self.freed);
        }
        self.freed += held;
    }
}

/// What keeps new views below a snapshot install
/// ([`Deployment::begin_install`]).
#[derive(Debug, Default)]
pub(crate) struct InstallHold {
    /// Whether any reason stands, for a reader that takes no lock.
    held: AtomicBool,
    reasons: parking_lot::Mutex<Reasons>,
}

/// Why views are held. Either reason alone keeps them held: an install can
/// begin while the one before it still waits to be published.
#[derive(Debug, Default)]
struct Reasons {
    /// The hold's id among the pending commits, while there is a reason.
    id: Option<u64>,
    /// Trees are being replaced, or an install failed among them.
    replacing: bool,
    /// Every tree holds a snapshot whose position is yet to be published.
    unpublished: bool,
}

impl Deployment {
    /// The room replacing `trees` takes, in the order given, each with the
    /// bytes it is replaced with, and then writing `tables` more beside
    /// them. A tree this store does not hold yet replaces nothing.
    ///
    /// # Errors
    ///
    /// The deployment's own tree is not open.
    pub fn room_to_replace(
        &self,
        trees: impl IntoIterator<Item = (TreeId, u64)>,
        tables: u64,
    ) -> StorageResult<InstallRoom> {
        let mut disk = Growth::default();
        let mut endpoints: smallvec::SmallVec<[(Arc<Footprint>, Growth); 2]> =
            smallvec::SmallVec::new();
        let mut replace = |tree: &lsm_tree::AnyTree, new: u64, held: u64| {
            disk.replace(new, held);
            // A replacement is written where the tree's newest tables go.
            let (folder, _) = tree.tree_config().tables_folder_for_level(0);
            let Some(footprint) = self.footprints().for_path(&folder) else {
                return;
            };
            match endpoints
                .iter_mut()
                .find(|(known, _)| Arc::ptr_eq(known, footprint))
            {
                Some((_, growth)) => growth.replace(new, held),
                None => {
                    let mut growth = Growth::default();
                    growth.replace(new, held);
                    endpoints.push((Arc::clone(footprint), growth));
                }
            }
        };
        // Where the trees of a set not open here are taken to go.
        let own = self.system_tree(Partition::Deployment)?;
        for (id, new) in trees {
            match self.tree_of(id) {
                Ok(tree) => replace(&tree, new, tree.disk_space()),
                Err(_) => replace(own, new, 0),
            }
        }
        replace(own, tables, 0);
        Ok(InstallRoom {
            endpoints: endpoints
                .into_iter()
                .map(|(footprint, growth)| (footprint, growth.peak.max(LEAST)))
                .collect(),
            disk: disk.peak.max(LEAST),
        })
    }

    /// Whether a snapshot install is under way: some trees may hold the
    /// snapshot and others what they held before, which together are no state
    /// of the group.
    #[must_use]
    pub fn install_unfinished(&self) -> bool {
        self.install_hold.held.load(Ordering::Acquire)
    }

    /// Say that a snapshot install is about to replace the first tree. Every
    /// view bound from here until the install is over stands below the
    /// replacements: a replaced tree refuses it, one not replaced yet answers
    /// the state before the install, and none shows a part of each. A reader
    /// that passed its fence before this is covered the same way.
    ///
    /// Once every tree is replaced the installer says so with
    /// [`Self::finish_install`] or [`Self::finish_install_unpublished`],
    /// before another may begin: both run under
    /// [`Self::with_metadata_exclusive`]. An installer that fails
    /// says neither, and views stay held until some install completes. One
    /// begun over an earlier hold keeps it: what was replaced since stands
    /// above it.
    pub fn begin_install(&self) {
        let mut reasons = self.install_hold.reasons.lock();
        reasons.replacing = true;
        if reasons.id.is_none() {
            reasons.id = Some(self.pending_commits().hold_views(|| self.next_seqno()));
            // No bound of the log settles a view while the trees are part one
            // state and part the other. Withdrawn before the install is told,
            // and settled again only after it is told over: whoever finds an
            // install unfinished and then a settled view knows it is over
            // meanwhile, and otherwise waits for that view.
            self.pending_commits().note_settled(0);
            self.install_hold.held.store(true, Ordering::Release);
        }
    }

    /// Say that every tree holds the snapshot and views may stand above it,
    /// unless an install before this one still waits to be published.
    pub fn finish_install(&self) {
        self.settle_install(|reasons| reasons.replacing = false);
    }

    /// Say that every tree holds the snapshot, whose position is yet to be
    /// published: views stay below it until [`Self::publish_install`].
    pub fn finish_install_unpublished(&self) {
        self.settle_install(|reasons| {
            reasons.replacing = false;
            reasons.unpublished = true;
        });
    }

    /// Say that the position of the snapshot installed is published: views
    /// may stand above it, unless another install began meanwhile.
    pub fn publish_install(&self) {
        self.settle_install(|reasons| reasons.unpublished = false);
    }

    /// Change why views are held, and let go of them with the last reason.
    fn settle_install(&self, change: impl FnOnce(&mut Reasons)) {
        let mut reasons = self.install_hold.reasons.lock();
        change(&mut reasons);
        if !reasons.replacing
            && !reasons.unpublished
            && let Some(id) = reasons.id.take()
        {
            // Before the fence opens: a read it lets through then binds a
            // view the replaced trees answer.
            self.pending_commits().release_views(id);
            self.install_hold.held.store(false, Ordering::Release);
            self.settle_view();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
