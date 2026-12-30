//! Opening a store's trees: the deployment's own, then a namespace's set, at
//! the store's open for every namespace its catalog holds live, and later
//! for one created since.
//!
//! Every tree of every set shares what the open set up: the sequence line,
//! the block cache, the write buffer, the maintenance budget and the
//! compaction room. A namespace's data partitions take the per-level
//! routing the deployment holds for them.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::namespace::{
    NAMESPACE_RECORD_PREFIX, NamespaceId, NamespaceRecord, NamespaceState,
    decode_namespace_record_key,
};

use super::OpenRepair;
use crate::engine::config::StorageConfig;
use crate::engine::open_sets::SetTrees;
use crate::engine::partition::Partition;
use crate::engine::routing::PartitionRouting;
use crate::engine::scope::{Scope, TreeId};
use crate::error::{StorageError, StorageResult};

/// What opening a tree takes, kept from the store's open for the namespaces
/// created later.
pub(crate) struct TreeOpener {
    /// The configuration the store opened with, its filesystem included.
    pub(crate) config: StorageConfig,
    pub(crate) seqno: lsm_tree::SharedSequenceNumberGenerator,
    pub(crate) cache: Arc<lsm_tree::Cache>,
    pub(crate) write_buffer: Arc<lsm_tree::WriteBufferBudget>,
    pub(crate) maintenance: Arc<lsm_tree::rate_limiter::RateLimiter>,
    pub(crate) capacity: Arc<lsm_tree::CapacityPool>,
    /// What every tree takes from the devices under it and from the live
    /// scan settings.
    pub(crate) tuning: Arc<TreeTuning>,
    pub(crate) repair_policy: lsm_tree::RepairPolicy,
    /// The per-level routing of each data partition that has one; a
    /// namespace's Schema tree stays single-tier. The node partition's also
    /// places the levels of the namespace's columnar tables.
    pub(crate) routing: HashMap<Partition, PartitionRouting>,
    /// Every columnar table's write-pressure series, of every namespace.
    #[cfg(feature = "columnar")]
    pub(crate) table_metrics: Arc<crate::engine::owned_metrics::TableMetrics>,
}

/// The settings every tree of a store opens with that can change while the
/// store runs: a tree opened later starts from what they are then.
pub(crate) struct TreeTuning {
    /// The I/O schedulers of the devices the trees lie on, asked once per
    /// volume for all of them, so one refresh switches every tree on it.
    io_policy: Arc<lsm_tree::IoPolicy>,
    /// The most a scan reads ahead in one request, in bytes.
    scan_read_ahead: std::sync::atomic::AtomicU32,
}

impl TreeTuning {
    /// The settings of a store that opens with `scan_read_ahead` bytes.
    pub(crate) fn new(scan_read_ahead: u32) -> Self {
        Self {
            io_policy: Arc::new(lsm_tree::IoPolicy::new()),
            scan_read_ahead: std::sync::atomic::AtomicU32::new(scan_read_ahead),
        }
    }

    /// `config` with the settings as they are now.
    pub(crate) fn apply(&self, config: lsm_tree::Config) -> lsm_tree::Config {
        config
            .use_io_policy(Arc::clone(&self.io_policy))
            .scan_read_ahead(self.scan_read_ahead())
    }

    /// The scan read-ahead limit trees open with now.
    pub(crate) fn scan_read_ahead(&self) -> u32 {
        self.scan_read_ahead
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sets the limit trees opened from now on start with.
    pub(crate) fn set_scan_read_ahead(&self, bytes: u32) {
        self.scan_read_ahead
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The record of the devices' schedulers the trees share.
    pub(crate) fn io_policy(&self) -> &lsm_tree::IoPolicy {
        &self.io_policy
    }
}

impl TreeOpener {
    /// `config` with what every tree of the store shares.
    fn shared(&self, config: lsm_tree::Config) -> lsm_tree::Config {
        self.tuning
            .apply(config)
            .use_cache(Arc::clone(&self.cache))
            .write_buffer_budget(Arc::clone(&self.write_buffer))
            .compaction_rate_limiter(Arc::clone(&self.maintenance))
            .compaction_capacity(Arc::clone(&self.capacity))
    }

    /// Open the deployment's own tree of `part`, its levels placed by
    /// `routing`, or all on the primary endpoint without one, repaired in
    /// place when its structure is damaged.
    ///
    /// # Errors
    ///
    /// The tree cannot be opened or repaired.
    pub(super) fn open_system(
        &self,
        part: Partition,
        routing: Option<&PartitionRouting>,
    ) -> StorageResult<(lsm_tree::AnyTree, Option<OpenRepair>)> {
        let id = TreeId::system(part);
        let (tree, repair) = self
            .shared(
                self.config
                    .to_tree_config_with_routing(id, Arc::clone(&self.seqno), routing),
            )
            .open_or_repair(self.repair_policy)?;
        let repair = repair.map(|report| {
            tracing::warn!(
                partition = part.name(),
                recovered = report.recovered,
                salvaged = report.salvaged,
                scope = ?report.wal_replay_scope(),
                "partition tree structurally repaired at open"
            );
            OpenRepair {
                tree: id,
                replay_scope: report.wal_replay_scope(),
                report,
            }
        });
        Ok((tree, repair))
    }

    /// Load the per-level routing of every partition but the deployment's
    /// records, or draw it up and persist it on the first open against this
    /// endpoint set, and open the deployment's other trees into `trees` by
    /// theirs; a namespace's take the same routing when its set opens.
    /// Returns where each partition's flushes land: the endpoint of its
    /// level 0. The Schema trees stay single-tier on the primary endpoint:
    /// metadata is small and read first.
    ///
    /// # Errors
    ///
    /// A routing cannot be read or persisted, or a tree cannot be opened or
    /// repaired.
    pub(super) fn open_routed(
        &mut self,
        records: &lsm_tree::AnyTree,
        trees: &mut HashMap<Partition, lsm_tree::AnyTree>,
        repairs: &mut Vec<OpenRepair>,
    ) -> StorageResult<HashMap<Partition, std::path::PathBuf>> {
        let mut flush_landing: HashMap<Partition, std::path::PathBuf> = HashMap::new();
        for part in [Partition::Deployment, Partition::Schema] {
            flush_landing.insert(part, self.config.data_dir().to_path_buf());
        }
        for &part in Partition::all() {
            if part == Partition::Deployment {
                continue;
            }
            let routing = if part == Partition::Schema {
                None
            } else {
                Some(super::load_or_init_partition_routing(
                    records,
                    &self.seqno,
                    &self.config.endpoints,
                    part,
                    self.config.relocated,
                )?)
            };
            if let Some(endpoint) = routing
                .as_ref()
                .and_then(|routing| routing.levels.get(&0))
                .and_then(|id| self.config.endpoints.iter().find(|e| &e.id == id))
            {
                flush_landing.insert(part, endpoint.path.clone());
            }
            if part.is_deployment() {
                let (tree, repair) = self.open_system(part, routing.as_ref())?;
                repairs.extend(repair);
                trees.insert(part, tree);
            } else if let Some(routing) = routing {
                self.routing.insert(part, routing);
            }
        }
        Ok(flush_landing)
    }

    /// Open every namespace the catalog in `records` holds live, and every
    /// one whose trees lie on disk: the journal's replay and the proof of
    /// what the trees cover reach any of them, also while the catalog itself
    /// is owed a rebuild. What is left of a dropped one goes to `reaper`.
    ///
    /// # Errors
    ///
    /// The namespace directories cannot all be listed: a namespace whose
    /// creation only the journal holds would be left out of the proof. The
    /// catalog cannot be read, or a namespace's trees cannot be opened or
    /// repaired.
    pub(super) fn open_known_namespaces(
        &self,
        records: &lsm_tree::AnyTree,
        reaper: &crate::engine::namespace_reaper::Reaper,
        repairs: &mut Vec<OpenRepair>,
    ) -> StorageResult<std::collections::BTreeMap<NamespaceId, SetTrees>> {
        let mut to_open = namespaces_on_disk(&self.config.endpoints)?;
        for (id, record) in catalog_at(records, self.seqno.get())? {
            if record.state == NamespaceState::Live {
                to_open.insert(id);
            } else if to_open.remove(&id) {
                // What a dropped namespace's removal left, a crash or an open
                // file in its way, is never opened and goes behind the open:
                // nothing reads it again. A drop whose files are already gone
                // leaves nothing to hand over.
                reaper.remove_once_closed(id, Vec::new());
            }
        }
        let mut sets = std::collections::BTreeMap::new();
        for id in to_open {
            let (set, repaired) = self.open_namespace(id, records)?;
            repairs.extend(repaired);
            sets.insert(id, set);
        }
        Ok(sets)
    }

    /// Open namespace `namespace`'s trees, one per partition a namespace
    /// holds, creating those that do not exist yet, each repaired in place
    /// when its structure is damaged; the repairs come back for the open to
    /// account for. The set reads its index tree through the installations
    /// that tree records.
    ///
    /// # Errors
    ///
    /// A tree cannot be opened or repaired, or its installations cannot be
    /// read.
    ///
    /// The trees write with the namespace's storage settings as `records`,
    /// the deployment's records tree, holds them now.
    pub(crate) fn open_namespace(
        &self,
        namespace: NamespaceId,
        records: &lsm_tree::AnyTree,
    ) -> StorageResult<(SetTrees, Vec<OpenRepair>)> {
        let storage = storage_at(records, namespace)?;
        let mut set = SetTrees::new(Scope::Namespace(namespace));
        let mut repairs = Vec::new();
        let thresholds = self.config.backpressure.to_thresholds();
        for part in Scope::Namespace(namespace).partitions() {
            let tree_config = self
                .shared(self.config.to_tree_config_with_routing(
                    TreeId::namespace(namespace, part),
                    Arc::clone(&self.seqno),
                    self.routing.get(&part),
                ))
                .data_block_compression_policy(
                    self.config.namespace_compression_policy(part, &storage)?,
                );
            let (tree, repair) = tree_config.open_or_repair(self.repair_policy)?;
            if let Some(report) = repair {
                tracing::warn!(
                    %namespace,
                    partition = part.name(),
                    recovered = report.recovered,
                    salvaged = report.salvaged,
                    scope = ?report.wal_replay_scope(),
                    "partition tree structurally repaired at open"
                );
                repairs.push(OpenRepair {
                    tree: TreeId::namespace(namespace, part),
                    replay_scope: report.wal_replay_scope(),
                    report,
                });
            }
            // The monitor's per-tree verdict needs thresholds to compute
            // against: they default to off inside the tree.
            let inner = match &tree {
                lsm_tree::AnyTree::Standard(t) => t,
                lsm_tree::AnyTree::Blob(bt) => &bt.index,
            };
            inner.update_runtime_config(|cfg| cfg.backpressure = thresholds)?;
            set.insert(part, tree);
        }
        let idx = set
            .get(Partition::Idx)
            .ok_or_else(|| StorageError::PartitionNotFound {
                name: Partition::Idx.name().to_string(),
            })?;
        let installations = crate::engine::installation::Installations::load(idx)?;
        let set = set.with_installations(installations).with_storage(storage);
        #[cfg(feature = "columnar")]
        let set = {
            let (registry, table_repairs) = self.open_tables(namespace, set.storage_cell())?;
            set.with_columnar(registry, table_repairs)
        };
        Ok((set, repairs))
    }

    /// Open namespace `namespace`'s `STORAGE COLUMNAR` table registry, which
    /// re-opens every table tree of it already on disk, repairing one whose
    /// open fails structurally.
    ///
    /// # Errors
    ///
    /// The registry's directory cannot be made or read, or a table tree
    /// cannot be opened or repaired.
    ///
    /// A table tree opened at any time writes with the namespace's storage
    /// settings `storage` holds then.
    #[cfg(feature = "columnar")]
    fn open_tables(
        &self,
        namespace: NamespaceId,
        storage: Arc<parking_lot::RwLock<coordinode_core::namespace::NamespaceStorage>>,
    ) -> StorageResult<(
        Arc<crate::columnar::ColumnarTableRegistry>,
        Vec<crate::columnar::TableRepair>,
    )> {
        // The store's filesystem (a memory one for a store kept in memory),
        // so no table tree touches the host's when the store is virtual.
        let fs: Arc<dyn lsm_tree::fs::Fs> = self
            .config
            .fs
            .clone()
            .unwrap_or_else(|| Arc::new(lsm_tree::fs::StdFs));
        let tree_config = {
            let config = self.config.clone();
            let seqno = Arc::clone(&self.seqno);
            let routing = self.routing.get(&Partition::Node).cloned();
            let tuning = Arc::clone(&self.tuning);
            move |table_id: &str| {
                let tree = tuning.apply(config.to_table_tree_config(
                    namespace,
                    table_id,
                    Arc::clone(&seqno),
                    routing.as_ref(),
                ));
                // A table holds node rows: it takes the node partition's codecs
                // of the namespace. A codec the build cannot write was refused
                // for the namespace's partitions already; the table keeps the
                // deployment's then.
                match config.namespace_compression_policy(Partition::Node, &storage.read()) {
                    Ok(policy) => tree.data_block_compression_policy(policy),
                    Err(e) => {
                        tracing::warn!(%namespace, error = %e, "table keeps the deployment's codecs");
                        tree
                    }
                }
            }
        };
        let (registry, repairs) = crate::columnar::ColumnarTableRegistry::open(
            fs,
            crate::columnar::TableTreeSettings {
                namespace,
                config: Box::new(tree_config),
                roots: self
                    .config
                    .endpoints
                    .iter()
                    .map(|endpoint| {
                        endpoint
                            .path
                            .join(Scope::Namespace(namespace).dir())
                            .join(crate::columnar::TABLES_DIR)
                    })
                    .collect(),
                cache: Arc::clone(&self.cache),
                maintenance: Arc::clone(&self.maintenance),
                write_buffer: Arc::clone(&self.write_buffer),
                capacity: Arc::clone(&self.capacity),
                column_encoding: crate::columnar::TableTreeSettings::column_encoding_from(
                    self.config.columnar_encoded_from_level,
                ),
                backpressure: self.config.backpressure.to_thresholds(),
                metrics: self.table_metrics.of_namespace(namespace),
            },
        )?;
        // Before anything collects history here. A store opened to be read
        // is not written to, and serves no view of a group's log.
        if !self.config.read_base {
            for id in registry.table_ids() {
                if let Some(tree) = registry.get(&id) {
                    let repair = repairs.iter().find(|repair| repair.table == id);
                    // Nothing is completed in a damaged table a rebuild
                    // replaces whole. Any other is refused here: its records
                    // of the log can read well beside this one.
                    let completed =
                        crate::engine::coverage::complete_replaced(&tree, repair.is_some());
                    crate::engine::coverage::none_if_owed(completed, || {
                        let owed = super::read_rebuild_intents(self.config.data_dir())?.tables;
                        Ok(repair.is_some_and(|repair| repair.is_lossy())
                            || owed
                                .iter()
                                .any(|(of, table)| *of == namespace && *table == id))
                    })?;
                }
            }
        }
        Ok((Arc::new(registry), repairs))
    }
}

/// The namespaces whose directory lies under any of `endpoints`. A namespace's
/// directory is made only when its set opens, which only a namespace its
/// catalog created does: the directories name the namespaces whose trees the
/// store holds even while the catalog that says so is owed a rebuild. A
/// store kept in memory lists none.
///
/// # Errors
///
/// An endpoint's namespace directory or an entry of it cannot be read: a
/// namespace missing from a partial listing may still have a directory.
pub(crate) fn namespaces_on_disk(
    endpoints: &[crate::engine::config::EndpointConfig],
) -> StorageResult<std::collections::BTreeSet<NamespaceId>> {
    let mut found = std::collections::BTreeSet::new();
    for endpoint in endpoints {
        let dir = endpoint.path.join(crate::engine::scope::NAMESPACES_DIR);
        let failed = |e: std::io::Error| {
            StorageError::Io(format!(
                "list the namespace directories in {}: {e}",
                dir.display()
            ))
        };
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            // No namespace directory made on this endpoint yet.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(failed(e)),
        };
        for entry in entries {
            let entry = entry.map_err(failed)?;
            if entry.file_type().map_err(failed)?.is_dir()
                && let Some(id) = entry
                    .file_name()
                    .to_str()
                    .and_then(NamespaceId::from_dir_name)
            {
                found.insert(id);
            }
        }
    }
    Ok(found)
}

/// The namespaces the catalog in `records`, the deployment's records tree,
/// holds at `seqno`, live and dropping, in id order.
///
/// # Errors
///
/// A record or its key does not decode, or the read fails.
pub(crate) fn catalog_at(
    records: &lsm_tree::AnyTree,
    seqno: lsm_tree::SeqNo,
) -> StorageResult<Vec<(NamespaceId, NamespaceRecord)>> {
    use lsm_tree::{AbstractTree as _, Guard as _};
    let mut out = Vec::new();
    for guard in records.prefix(NAMESPACE_RECORD_PREFIX, seqno, None) {
        let (key, value) = guard.into_inner()?;
        let malformed = || {
            StorageError::Serialization("a namespace record of the catalog does not decode".into())
        };
        let id = decode_namespace_record_key(&key).ok_or_else(malformed)?;
        let value = crate::engine::revision::payload_of(&value)?;
        out.push((id, NamespaceRecord::decode(value).ok_or_else(malformed)?));
    }
    Ok(out)
}

/// The storage settings of namespace `id` the catalog in `records` holds
/// now; none set for a namespace it records nothing of.
///
/// # Errors
///
/// The record does not decode, or the read fails.
pub(crate) fn storage_at(
    records: &lsm_tree::AnyTree,
    id: NamespaceId,
) -> StorageResult<coordinode_core::namespace::NamespaceStorage> {
    use lsm_tree::AbstractTree as _;
    let key = coordinode_core::namespace::namespace_record_key(id);
    match records.get(&key, lsm_tree::SeqNo::MAX)? {
        None => Ok(coordinode_core::namespace::NamespaceStorage::default()),
        Some(bytes) => NamespaceRecord::decode(crate::engine::revision::payload_of(&bytes)?)
            .map(|record| record.storage)
            .ok_or_else(|| {
                StorageError::Serialization(format!("the catalog record of {id} does not decode"))
            }),
    }
}

/// Whether the catalog in `records` holds a record of namespace `id` now,
/// live or dropping.
///
/// # Errors
///
/// The read fails.
pub(crate) fn known_at(records: &lsm_tree::AnyTree, id: NamespaceId) -> StorageResult<bool> {
    use lsm_tree::AbstractTree as _;
    let key = coordinode_core::namespace::namespace_record_key(id);
    Ok(records.contains_key(&key, lsm_tree::SeqNo::MAX)?)
}

/// Whether the catalog in `records` holds namespace `id` live at `seqno`.
///
/// # Errors
///
/// The record does not decode, or the read fails.
pub(crate) fn live_at(
    records: &lsm_tree::AnyTree,
    id: NamespaceId,
    seqno: lsm_tree::SeqNo,
) -> StorageResult<bool> {
    use lsm_tree::AbstractTree as _;
    let key = coordinode_core::namespace::namespace_record_key(id);
    match records.get(&key, seqno)? {
        None => Ok(false),
        Some(bytes) => NamespaceRecord::decode(crate::engine::revision::payload_of(&bytes)?)
            .map(|record| record.state == NamespaceState::Live)
            .ok_or_else(|| {
                StorageError::Serialization(format!("the catalog record of {id} does not decode"))
            }),
    }
}
