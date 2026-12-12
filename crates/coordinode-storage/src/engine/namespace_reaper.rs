//! The physical removal of dropped namespaces, behind the drop.
//!
//! A drop is done once the catalog says so; closing the namespace's trees
//! (which flushes and records a clean close) and removing its directories
//! follow behind it, each on a thread of its own. The drop's apply, a set's
//! last holder and the store's open only hand the work over: none of them
//! waits for the files, and a slow file system holds back neither
//! compaction nor another namespace's work.
//!
//! The closer closes a dropped set's trees. Once the last of them lets go,
//! the namespace's id joins the ready set, one entry per namespace, and the
//! remover is woken through a one-slot signal that never waits: a wake
//! already pending covers every id added before the remover takes the set.
//! A slow removal holds back no close. An id still ready when the store
//! closes is found again by the next open, which hands over every dropped
//! namespace whose directories remain.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lsm_tree::AnyTree;

use crate::engine::config::EndpointConfig;
use crate::engine::footprint::Footprints;
use crate::engine::scope::NamespaceId;
use crate::error::{StorageError, StorageResult};

/// A dropped namespace's trees left to the closer.
enum Close {
    /// Close `trees` and `tables`, namespace `id`'s, and make it ready for
    /// removal once every one of them lets go.
    Trees {
        id: NamespaceId,
        trees: Vec<AnyTree>,
        #[cfg(feature = "columnar")]
        tables: Option<Arc<crate::columnar::ColumnarTableRegistry>>,
    },
    /// Make namespace `id` ready for removal once every one of `closing`
    /// lets go.
    Closing {
        id: NamespaceId,
        closing: Vec<lsm_tree::TreeClose>,
    },
    Stop,
}

/// What holds one of the threads back while a test holds it, inside its
/// work.
#[cfg(any(test, feature = "test-faults"))]
type Hold = Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>;

/// Set by a test to have the next reaper started begin with its removals
/// held, so what a store's open hands over stays until the test lets it
/// go. Taken by that reaper: later ones start free.
#[cfg(test)]
pub(crate) static START_HELD: AtomicBool = AtomicBool::new(false);

/// The dropped namespaces whose directories nothing touches any more, and
/// the remover's wake.
struct Ready {
    /// no-std: spin::Mutex
    ids: parking_lot::Mutex<BTreeSet<NamespaceId>>,
    /// One slot: a wake already pending stands for every id added since.
    wake: flume::Sender<()>,
    /// Ids made ready so far, for tests of what is handed over.
    #[cfg(test)]
    made_ready: AtomicUsize,
}

impl Ready {
    /// Make namespace `id` ready for removal and wake the remover, never
    /// waiting.
    fn add(&self, id: NamespaceId) {
        #[cfg(test)]
        self.made_ready.fetch_add(1, Ordering::AcqRel);
        self.ids.lock().insert(id);
        // Full: a wake is pending and the remover takes this id with it.
        let _ = self.wake.try_send(());
    }

    /// Make namespace `id` ready now when nothing of `closing` is left, or
    /// from the last of it to let go.
    fn once_closed(self: &Arc<Self>, id: NamespaceId, closing: Vec<lsm_tree::TreeClose>) {
        if closing.is_empty() {
            self.add(id);
            return;
        }
        let left = Arc::new(AtomicUsize::new(closing.len()));
        for tree in closing {
            let (left, ready) = (Arc::clone(&left), Arc::clone(self));
            tree.on_closed(move || {
                // AcqRel: the closing that brings the count to zero sees every
                // other tree's closing before it makes the namespace ready.
                if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    ready.add(id);
                }
            });
        }
    }
}

/// The closer and the remover; dropping it stops both.
pub(crate) struct Reaper {
    closes: flume::Sender<Close>,
    ready: Arc<Ready>,
    stop: Arc<AtomicBool>,
    closer: Option<std::thread::JoinHandle<()>>,
    remover: Option<std::thread::JoinHandle<()>>,
    #[cfg(any(test, feature = "test-faults"))]
    closes_held: Hold,
    #[cfg(any(test, feature = "test-faults"))]
    removals_held: Hold,
}

impl Reaper {
    /// Start both threads; a dropped namespace's directories are found under
    /// `endpoints`, and what they held is released from `footprints` once
    /// they are gone.
    ///
    /// # Errors
    ///
    /// A thread cannot be started.
    pub(crate) fn start(
        endpoints: Vec<EndpointConfig>,
        footprints: Footprints,
    ) -> StorageResult<Self> {
        // Unbounded: a drop never waits for room. Each entry is a set
        // already out of the engine; how many sets are open at once is the
        // opening side's to bound, not the drop's.
        let (closes, close_jobs) = flume::unbounded();
        let (wake, woken) = flume::bounded(1);
        let ready = Arc::new(Ready {
            ids: parking_lot::Mutex::new(BTreeSet::new()),
            wake,
            #[cfg(test)]
            made_ready: AtomicUsize::new(0),
        });
        let stop = Arc::new(AtomicBool::new(false));
        #[cfg(any(test, feature = "test-faults"))]
        let (closes_held, removals_held): (Hold, Hold) = (Arc::default(), Arc::default());
        #[cfg(test)]
        {
            *removals_held.0.lock() = START_HELD.swap(false, Ordering::AcqRel);
        }
        let spawn = |name: &str, work: Box<dyn FnOnce() + Send>| {
            std::thread::Builder::new()
                .name(name.into())
                .spawn(work)
                .map_err(|e| StorageError::InvalidConfig(format!("{name} spawn: {e}")))
        };
        let closer = {
            let (stop, ready) = (Arc::clone(&stop), Arc::clone(&ready));
            #[cfg(any(test, feature = "test-faults"))]
            let held = Arc::clone(&closes_held);
            spawn(
                "coord-namespace-closer",
                Box::new(move || {
                    while let Ok(job) = close_jobs.recv() {
                        #[cfg(any(test, feature = "test-faults"))]
                        wait_while_held(&held, &stop);
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        match job {
                            Close::Stop => return,
                            Close::Trees {
                                id,
                                trees,
                                #[cfg(feature = "columnar")]
                                tables,
                            } => {
                                #[cfg_attr(not(feature = "columnar"), expect(unused_mut))]
                                let mut closing: Vec<
                                    lsm_tree::TreeClose,
                                > = trees.into_iter().map(AnyTree::close).collect();
                                #[cfg(feature = "columnar")]
                                if let Some(tables) = tables {
                                    closing.extend(tables.close_all());
                                }
                                ready.once_closed(id, closing);
                            }
                            Close::Closing { id, closing } => ready.once_closed(id, closing),
                        }
                    }
                }),
            )?
        };
        let remover = {
            let (stop, ready) = (Arc::clone(&stop), Arc::clone(&ready));
            #[cfg(any(test, feature = "test-faults"))]
            let held = Arc::clone(&removals_held);
            spawn(
                "coord-namespace-remover",
                Box::new(move || {
                    while woken.recv().is_ok() {
                        loop {
                            #[cfg(any(test, feature = "test-faults"))]
                            wait_while_held(&held, &stop);
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            let Some(id) = ready.ids.lock().pop_first() else {
                                break;
                            };
                            crate::engine::core::remove_namespace_dirs(
                                &crate::engine::core::namespace_dirs(&endpoints, id),
                                &footprints,
                            );
                        }
                    }
                }),
            )?
        };
        Ok(Self {
            closes,
            ready,
            stop,
            closer: Some(closer),
            remover: Some(remover),
            #[cfg(any(test, feature = "test-faults"))]
            closes_held,
            #[cfg(any(test, feature = "test-faults"))]
            removals_held,
        })
    }

    /// Close `trees` and `tables`, dropped namespace `id`'s, and have its
    /// directories removed once they let go, behind the caller.
    pub(crate) fn close(
        &self,
        id: NamespaceId,
        trees: Vec<AnyTree>,
        #[cfg(feature = "columnar")] tables: Option<Arc<crate::columnar::ColumnarTableRegistry>>,
    ) {
        self.hand_over(Close::Trees {
            id,
            trees,
            #[cfg(feature = "columnar")]
            tables,
        });
    }

    /// Have dropped namespace `id`'s directories removed once every one of
    /// `closing` lets go of them, behind the caller.
    pub(crate) fn remove_once_closed(&self, id: NamespaceId, closing: Vec<lsm_tree::TreeClose>) {
        if closing.is_empty() {
            self.ready.add(id);
        } else {
            self.hand_over(Close::Closing { id, closing });
        }
    }

    fn hand_over(&self, job: Close) {
        if self.closes.send(job).is_err() {
            // The closer is gone with the store: the next open removes it.
            tracing::warn!("a dropped namespace's close is left for the next open");
        }
    }

    /// Hold the closer inside its work while `held`.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn hold_closes(&self, held: bool) {
        set_held(&self.closes_held, held);
    }

    /// Hold the remover inside its work while `held`.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn hold_removals(&self, held: bool) {
        set_held(&self.removals_held, held);
    }

    /// The ids made ready for removal so far.
    #[cfg(test)]
    pub(crate) fn made_ready(&self) -> usize {
        self.ready.made_ready.load(Ordering::Acquire)
    }
}

impl Drop for Reaper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Under each hold's own lock: a thread that saw it held and the stop
        // unset before this is already waiting, and is woken.
        #[cfg(any(test, feature = "test-faults"))]
        {
            set_held(&self.closes_held, false);
            set_held(&self.removals_held, false);
        }
        // Each wakes a thread waiting for its next job; one inside its work
        // sees the flag before the next. A wake already pending does the
        // same for the remover.
        let _ = self.closes.send(Close::Stop);
        let _ = self.ready.wake.try_send(());
        for thread in [self.closer.take(), self.remover.take()]
            .into_iter()
            .flatten()
        {
            if thread.join().is_err() {
                tracing::error!("a namespace reaper thread panicked");
            }
        }
    }
}

#[cfg(any(test, feature = "test-faults"))]
fn wait_while_held(hold: &Hold, stop: &AtomicBool) {
    let (held, released) = &**hold;
    let mut held = held.lock();
    while *held && !stop.load(Ordering::Acquire) {
        released.wait(&mut held);
    }
}

#[cfg(any(test, feature = "test-faults"))]
fn set_held(hold: &Hold, held: bool) {
    let (flag, released) = &**hold;
    *flag.lock() = held;
    released.notify_all();
}
