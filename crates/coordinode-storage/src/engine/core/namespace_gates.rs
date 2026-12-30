//! The turns at opening and closing each namespace's set of trees. One
//! namespace's slow open, close or wait for its closed trees holds back only
//! that namespace's next open or close, never another namespace's, and a
//! drop or a settings change applied meanwhile never waits for it: the turn
//! in flight takes it over.

use std::sync::Arc;

use coordinode_core::namespace::{NamespaceId, NamespaceStorage};
use lsm_tree::AnyTree;

use super::Deployment;
use crate::engine::open_sets::SetTrees;
use crate::engine::scope::TreeId;
use crate::error::{StorageError, StorageResult};

/// One namespace's opens and closes in flight.
#[derive(Default)]
struct Gate {
    /// An open or close of the set runs; the next one waits for its turn.
    taken: bool,
    /// Turns asked for and not ended, those still waiting included.
    in_flight: usize,
    /// The namespace was dropped while a turn was in flight: the turn that
    /// holds its trees hands them the removal, or the last turn to end
    /// removes the directories.
    dropped: bool,
    /// Storage settings committed while the set was out of the engine: the
    /// turn applies them before it publishes the set.
    storage: Option<NamespaceStorage>,
    /// The closing signals of the trees closed for being idle, which the
    /// next open waits for: until then the closed trees may still touch
    /// their directories.
    closing: Vec<lsm_tree::TreeClose>,
    /// An open of the set failed part way and may have left files: a drop
    /// has them removed although no set of the namespace is open or closed.
    left_files: bool,
    /// The trees of a set out of the engine to be closed, while their
    /// memtables may hold what no table does. Set and cleared together with
    /// the set's removal and return, so the open sets and this list never
    /// both miss them.
    unwritten: Vec<(TreeId, AnyTree)>,
}

impl Gate {
    /// Whether the entry holds nothing a later open, close or drop needs.
    fn idle(&self) -> bool {
        self.closing.is_empty() && !self.left_files && self.unwritten.is_empty()
    }
}

/// What [`AFTER_TAKEN`] runs.
#[cfg(test)]
type TakenHook = Box<dyn FnOnce()>;

#[cfg(test)]
std::thread_local! {
    /// Runs once on this thread right after a close took a namespace's set
    /// out of the engine, before it writes the set's memtables to tables.
    pub(super) static AFTER_TAKEN: core::cell::RefCell<Option<TakenHook>> =
        const { core::cell::RefCell::new(None) };
}

#[derive(Default)]
struct GateTable {
    by_namespace: rustc_hash::FxHashMap<NamespaceId, Gate>,
    /// Counts the scan read-ahead changes: a turn that opened its trees
    /// under an earlier one applies the limit before it publishes.
    scan_epoch: u64,
}

/// Every namespace's turns.
#[derive(Default)]
pub(super) struct NamespaceGates {
    /// Held only to read or change the table, never over a tree's open,
    /// flush, close or wait. no-std: spin::Mutex
    table: parking_lot::Mutex<GateTable>,
    /// Signalled whenever a turn ends.
    turn_ended: parking_lot::Condvar,
    /// Orders the scan read-ahead changes among themselves, so the last
    /// limit set is the one every tree keeps. no-std: spin::Mutex
    scan_change: parking_lot::Mutex<()>,
}

/// A namespace's turn at opening or closing its set: until it drops, no
/// other open or close of that namespace runs.
pub(crate) struct Turn<'a> {
    deployment: &'a Deployment,
    namespace: NamespaceId,
    /// The scan read-ahead change the turn's trees took their limit under.
    scan_epoch: u64,
}

impl Deployment {
    /// Namespace `namespace`'s turn, once no other open or close of it runs.
    pub(super) fn namespace_turn(&self, namespace: NamespaceId) -> Turn<'_> {
        let gates = &self.namespace_gates;
        let mut table = gates.table.lock();
        table.by_namespace.entry(namespace).or_default().in_flight += 1;
        loop {
            let scan_epoch = table.scan_epoch;
            let gate = table.by_namespace.entry(namespace).or_default();
            if !gate.taken {
                gate.taken = true;
                return Turn {
                    deployment: self,
                    namespace,
                    scan_epoch,
                };
            }
            gates.turn_ended.wait(&mut table);
        }
    }

    /// Whether namespace `namespace` still has an entry among the turns.
    #[cfg(test)]
    pub(super) fn gate_kept(&self, namespace: NamespaceId) -> bool {
        self.namespace_gates
            .table
            .lock()
            .by_namespace
            .contains_key(&namespace)
    }

    /// Namespace `namespace`'s turn, or none while an open or close of it
    /// runs.
    pub(super) fn try_namespace_turn(&self, namespace: NamespaceId) -> Option<Turn<'_>> {
        let mut table = self.namespace_gates.table.lock();
        let scan_epoch = table.scan_epoch;
        let gate = table.by_namespace.entry(namespace).or_default();
        if gate.taken {
            return None;
        }
        gate.taken = true;
        gate.in_flight += 1;
        Some(Turn {
            deployment: self,
            namespace,
            scan_epoch,
        })
    }

    /// Have trees opened from now on scan at most `bytes` ahead, and the
    /// turns in flight apply it before they publish. Returns the guard that
    /// orders this change before the next one.
    pub(super) fn begin_scan_change(&self, bytes: u32) -> parking_lot::MutexGuard<'_, ()> {
        let change = self.namespace_gates.scan_change.lock();
        let mut table = self.namespace_gates.table.lock();
        self.opener.tuning.set_scan_read_ahead(bytes);
        // One per change an operator makes: never near u64::MAX.
        table.scan_epoch += 1;
        change
    }

    /// Note namespace `id`'s committed storage settings: the open set
    /// returned takes them; with the set out of the engine, the turn in
    /// flight takes them before it publishes, and a later open reads them
    /// from the catalog.
    pub(super) fn note_namespace_storage(
        &self,
        id: NamespaceId,
        storage: NamespaceStorage,
    ) -> Option<Arc<SetTrees>> {
        let mut table = self.namespace_gates.table.lock();
        if let Some(set) = self.coordinator.sets().namespace(id) {
            return Some(set);
        }
        if let Some(gate) = table.by_namespace.get_mut(&id) {
            gate.storage = Some(storage);
        }
        None
    }

    /// The namespaces this store holds trees or files of: those whose set is
    /// open, and those closed for being idle, opening or closing, whose entry
    /// among the turns stays.
    pub(super) fn held_namespaces(&self) -> std::collections::BTreeSet<NamespaceId> {
        let table = self.namespace_gates.table.lock();
        let mut held: std::collections::BTreeSet<NamespaceId> =
            table.by_namespace.keys().copied().collect();
        held.extend(self.coordinator.sets().namespace_ids());
        held
    }

    /// Every tree that may hold an entry no table does: the open ones and
    /// those of a set out of the engine to be closed and not yet written to
    /// tables. What drops a log's entries flushes these; a tree not listed
    /// has in its tables everything it took.
    pub(super) fn trees_with_closing(&self) -> Vec<(TreeId, AnyTree)> {
        // Under the table, where a closing set leaves and returns.
        let table = self.namespace_gates.table.lock();
        let mut trees = self.coordinator.sets().list();
        for gate in table.by_namespace.values() {
            trees.extend(gate.unwritten.iter().cloned());
        }
        trees
    }

    /// Take namespace `id`'s set out of the engine and have its directories
    /// removed once nothing works in them, without waiting for it: a turn in
    /// flight takes the removal over. Its tables' series go now.
    pub(super) fn retire_namespace(&self, id: NamespaceId) {
        let closing = {
            let mut table = self.namespace_gates.table.lock();
            // Under the table: no set of the namespace is published past
            // this. An open in flight that takes its series again after it
            // finds the drop noted below and takes them out itself.
            self.table_metrics.drop_namespace(id);
            if let Some(set) = self.coordinator.sets().remove(id) {
                drop(table);
                set.retire_on_drop(&self.reaper);
                return;
            }
            match table.by_namespace.get_mut(&id) {
                Some(gate) if gate.in_flight > 0 => {
                    gate.dropped = true;
                    return;
                }
                Some(_) => table
                    .by_namespace
                    .remove(&id)
                    .map(|gate| gate.closing)
                    .unwrap_or_default(),
                // Never opened by this store: the store's open opened every
                // live namespace with files and handed every dropped one's
                // over, a set closed for being idle keeps its entry, and so
                // does an open that failed part way. Nothing is on disk.
                None => return,
            }
        };
        self.reaper.remove_once_closed(id, closing);
    }
}

impl Turn<'_> {
    /// Take the namespace's set out of the engine to close it; `None` when it
    /// is not open. Until [`Self::written`] or [`Self::put_back`], its trees
    /// stay in [`Deployment::trees_with_closing`].
    pub(super) fn take_unwritten(&self) -> Option<Arc<SetTrees>> {
        let taken = {
            let mut table = self.deployment.namespace_gates.table.lock();
            let taken = self.deployment.coordinator.sets().remove(self.namespace)?;
            table
                .by_namespace
                .entry(self.namespace)
                .or_default()
                .unwritten = taken.iter().map(|(id, tree)| (id, tree.clone())).collect();
            taken
        };
        #[cfg(test)]
        if let Some(hook) = AFTER_TAKEN.with(|hook| hook.borrow_mut().take()) {
            hook();
        }
        Some(taken)
    }

    /// The set taken by [`Self::take_unwritten`] is whole in its tables.
    pub(super) fn written(&self) {
        let written = {
            let mut table = self.deployment.namespace_gates.table.lock();
            let gate = table.by_namespace.get_mut(&self.namespace);
            gate.map(|gate| std::mem::take(&mut gate.unwritten))
        };
        // Let go outside the table: other namespaces' turns go through it.
        drop(written);
    }

    /// Put `set`, taken by [`Self::take_unwritten`] and not closed, back into
    /// the engine, unless the namespace was dropped meanwhile: the set then
    /// removes the directories as it goes. A tree that refuses the scan limit
    /// changed meanwhile keeps its own: the set holds entries no table does,
    /// so it is not let go for that.
    pub(super) fn put_back(&mut self, set: Arc<SetTrees>) {
        let returned = self.publish_with(set, |set, bytes| {
            if let Err(e) = super::retune_scan_read_ahead(set, bytes) {
                tracing::warn!(error = %e, "an idle namespace keeps its earlier scan limit");
            }
            Ok(())
        });
        if let Err(e) = returned {
            tracing::debug!(error = %e, "an idle namespace's set was not put back");
        }
    }

    /// The closing signals of the trees last closed for being idle, which an
    /// open waits for before it opens them again.
    pub(super) fn take_closing(&self) -> Vec<lsm_tree::TreeClose> {
        let mut table = self.deployment.namespace_gates.table.lock();
        table
            .by_namespace
            .get_mut(&self.namespace)
            .map(|gate| std::mem::take(&mut gate.closing))
            .unwrap_or_default()
    }

    /// Keep `closing`, the signals of the trees just closed, for the next
    /// open, or the removal of a namespace dropped meanwhile.
    pub(super) fn put_closing(&self, closing: Vec<lsm_tree::TreeClose>) {
        let mut table = self.deployment.namespace_gates.table.lock();
        table
            .by_namespace
            .entry(self.namespace)
            .or_default()
            .closing
            .extend(closing);
    }

    /// Note that this turn's open failed part way and may have left files,
    /// so a drop of the namespace has them removed.
    pub(super) fn left_files(&self) {
        let mut table = self.deployment.namespace_gates.table.lock();
        table
            .by_namespace
            .entry(self.namespace)
            .or_default()
            .left_files = true;
    }

    /// Put `set` into the engine with the settings committed while it was
    /// out: the storage settings and scan limit changed since its trees
    /// opened apply before anything reaches it.
    ///
    /// # Errors
    ///
    /// [`StorageError::UnknownNamespace`] when the namespace was dropped
    /// meanwhile; its directories go once the set does. A tree refuses the
    /// scan limit.
    pub(super) fn publish(&mut self, set: Arc<SetTrees>) -> StorageResult<Arc<SetTrees>> {
        self.publish_with(set, super::retune_scan_read_ahead)
    }

    /// [`Self::publish`], a scan limit changed meanwhile applied by `retune`.
    fn publish_with(
        &mut self,
        set: Arc<SetTrees>,
        retune: impl Fn(&SetTrees, u32) -> StorageResult<()>,
    ) -> StorageResult<Arc<SetTrees>> {
        let deployment = self.deployment;
        loop {
            let (storage, scan_epoch) = {
                let mut table = deployment.namespace_gates.table.lock();
                let scan_epoch = table.scan_epoch;
                let gate = table.by_namespace.entry(self.namespace).or_default();
                if gate.dropped {
                    // The set holds the trees: its drop removes the
                    // directories once they let go, not the turn's end, and
                    // with them what an earlier failed open left.
                    gate.dropped = false;
                    gate.left_files = false;
                    // Nothing of a dropped namespace is needed again. `set`
                    // holds the trees, so none closes under the table.
                    gate.unwritten = Vec::new();
                    drop(table);
                    // This open may have taken the series after the drop.
                    deployment.table_metrics.drop_namespace(self.namespace);
                    set.retire_on_drop(&deployment.reaper);
                    return Err(StorageError::UnknownNamespace {
                        namespace: self.namespace,
                    });
                }
                let storage = gate.storage.take();
                if storage.is_none() && scan_epoch == self.scan_epoch {
                    // The open set holds the files from here on.
                    gate.left_files = false;
                    // The open sets show its trees again.
                    gate.unwritten = Vec::new();
                    deployment.coordinator.sets().insert(Arc::clone(&set));
                    return Ok(set);
                }
                (storage, scan_epoch)
            };
            if let Some(storage) = storage {
                deployment.apply_storage_to(self.namespace, &set, storage);
            }
            if scan_epoch != self.scan_epoch {
                retune(&set, deployment.opener.tuning.scan_read_ahead())?;
                self.scan_epoch = scan_epoch;
            }
        }
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let gates = &self.deployment.namespace_gates;
        let removal = {
            let mut table = gates.table.lock();
            let gate = table.by_namespace.entry(self.namespace).or_default();
            gate.taken = false;
            // This turn counted itself in when it was asked for.
            gate.in_flight -= 1;
            if gate.in_flight > 0 {
                None
            } else if gate.dropped {
                table
                    .by_namespace
                    .remove(&self.namespace)
                    .map(|gate| gate.closing)
            } else {
                // Settings noted for a publication that did not happen: the
                // next open reads them from the catalog.
                gate.storage = None;
                if gate.idle() {
                    table.by_namespace.remove(&self.namespace);
                }
                None
            }
        };
        gates.turn_ended.notify_all();
        if let Some(closing) = removal {
            // An open that failed may have taken the series after the drop.
            self.deployment.table_metrics.drop_namespace(self.namespace);
            self.deployment
                .reaper
                .remove_once_closed(self.namespace, closing);
        }
    }
}
