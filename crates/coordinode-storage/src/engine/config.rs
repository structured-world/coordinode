//! Storage engine configuration.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use lsm_tree::CompressionType;
use serde::{Deserialize, Serialize};

use crate::cache::config::TieredCacheConfig;
use crate::engine::merge::{CounterMerge, DocumentMerge, PostingListMerge};
use crate::engine::partition::Partition;
use crate::engine::scope::TreeId;

// ── Storage endpoint types (storage stack Layer 1) ──────────────────────

/// Physical media type backing a storage endpoint.
///
/// Metadata only — does not determine durability or redundancy semantics.
/// The same media can be used as `Durable` (RAID), `Degraded` (single drive),
/// or `Volatile` (cache file). The operator marks `durability` explicitly per
/// endpoint at config time.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Media {
    /// Spinning HDD.
    #[default]
    Hdd,
    /// SATA / SAS SSD.
    Ssd,
    /// NVMe SSD.
    Nvme,
    /// In-process RAM (memory shard, in-memory cache file).
    Ram,
}

/// Durability class of a storage endpoint — declares what redundancy the
/// underlying media provides and what cluster-level invariants apply to data
/// stored here.
///
/// Operator-marked at config time. NEVER inferred from media kind — the same
/// SSD can be `Durable` (in RAID-1), `Degraded` (single drive primary
/// storage), or `Volatile` (cache file). The placement engine reads this
/// flag to enforce the invariants listed on each variant.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Durability {
    /// Hardware-redundant media (RAID-1/5/6/10/60, replicated SAN, iSCSI
    /// with backend mirror). Crash / reboot leaves data intact. Can be the
    /// sole copy of data in the cluster (RF=1 allowed). Page-level ECC is
    /// OPTIONAL on `Durable` (RAID's own ECC already covers bit-rot).
    #[default]
    Durable,
    /// Single drive without hardware redundancy. Drive death = data loss
    /// unless protected by another mechanism, so data here MUST have EITHER
    /// segment EC OR a cluster replica configured. Page-level ECC is enabled
    /// by default to catch media read errors when no array-level recovery
    /// is available.
    Degraded,
    /// Volatile storage — any failure (power loss, process restart) erases
    /// the data. RAM, NVMe-as-cache, write-buffer NVMe. Data here MUST have
    /// a `Durable` copy at cluster level, so the cluster survives loss of
    /// ALL `Volatile` endpoints without data loss. Segment EC NEVER applied
    /// to `Volatile` (chunks all on volatile = useless: power-off erases
    /// all chunks simultaneously).
    Volatile,
}

/// Storage tier within a server — drives placement preference between
/// endpoints of differing media + access cost.
///
/// Tier hierarchy (fastest first): `Memory > HotCache > Hot > Warm > Cold`.
/// Per-LSM-level routing maps L0-L1 → `Hot`-tier endpoint, L2-L3 →
/// `Warm`, L4+ → `Cold`. Cache layers (DRAM, NVMe cache file) are
/// orthogonal — they live in-process, not as `Volatile` endpoints.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// In-process RAM. Only `Volatile` endpoints belong here.
    Memory,
    /// NVMe-as-cache (`Volatile`). Cache files live here.
    HotCache,
    /// Hot data (NVMe or SSD typically, `Durable` or `Degraded`).
    Hot,
    /// Warm data (SSD or fast HDD, `Durable` or `Degraded`).
    #[default]
    Warm,
    /// Cold archival data (HDD typically, `Durable`).
    Cold,
}

/// Configuration of one storage endpoint — one mount point on the local
/// server, with its own media, durability profile, capacity, and tier.
///
/// This is the **Layer 1** primitive in the storage stack. Multiple
/// endpoints per node are the normal case (CoordiNode runs against 40-disk
/// JBODs routinely); the single-endpoint case is just a one-element
/// `endpoints` vec passed to [`StorageConfig::with_endpoints`].
///
/// The full physical layout — per-LSM-level placement (L0-L1 → NVMe, L4+ →
/// HDD), cascade eviction across endpoints, WAL/oplog segment routing — is
/// driven by the placement and capacity-tracking layers that consume this
/// type. This module establishes only the configuration surface.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointConfig {
    /// Unique identifier for this endpoint (operator-chosen; appears in
    /// metrics, logs, placement rules). Example: `"ep-3b"`, `"nvme-cache-0"`.
    /// MUST be non-empty and unique within a `StorageConfig.endpoints` list
    /// — validated in [`StorageConfig::with_endpoints`].
    pub id: String,
    /// Server identifier the endpoint physically lives on. `None` in CE
    /// single-node deployments (server identity is implicit — the process
    /// itself). EE multi-server deployments populate this from the cluster
    /// topology layer so endpoints in the same `StorageConfig` can
    /// be distinguished by physical host when topology-aware placement
    /// rules apply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<String>,
    /// Mount-point path on the local filesystem. The endpoint owns this
    /// directory tree exclusively — multiple endpoints MUST NOT share a
    /// path (validated in [`StorageConfig::with_endpoints`]). Special
    /// value `"memory"` (combined with `media: Ram`) marks an in-process
    /// endpoint with no filesystem backing.
    pub path: PathBuf,
    /// Physical media kind — metadata only, does not determine durability.
    pub media: Media,
    /// Durability class — operator-marked, drives the durability invariants.
    pub durability: Durability,
    /// Storage tier — drives placement preference.
    pub tier: Tier,
    /// Physical capacity in bytes. `0` means "untracked" — the placement
    /// engine cannot enforce the hard limit without this. Optional in config:
    /// omitting it leaves the endpoint untracked.
    #[serde(default)]
    pub capacity_bytes: u64,
    /// Total owned-footprint ceiling in bytes: the space the file system
    /// allocates to every file the database keeps under this endpoint
    /// (journal, tables, value files, indexes, metadata, captures, scratch)
    /// never passes it. Growth is charged before it is written; a client
    /// write that does not fit beside what is held and owed is refused with
    /// `CapacityExhausted`. Other processes' files on the same file system
    /// are not counted: the free-space reserve
    /// ([`StorageConfig::min_free_bytes`]) guards the volume. `0` means no
    /// limit. When both `capacity_bytes` and `hard_limit_bytes` are non-zero,
    /// `hard_limit_bytes` MUST be `<= capacity_bytes`, validated in
    /// [`StorageConfig::with_endpoints`]. Cascade eviction triggers at 95% of
    /// it when non-zero.
    #[serde(default)]
    pub hard_limit_bytes: u64,
    /// The part of [`hard_limit_bytes`](Self::hard_limit_bytes) client writes
    /// leave free for flushes, space-reclaiming compactions and the store's
    /// recovery records. Inside the limit, not added to it. `None` takes
    /// [`default_recovery_reserve`]: a sixteenth of the limit, at least the
    /// room one recovery record may need.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_reserve_bytes: Option<u64>,
    /// Per-block Reed-Solomon ECC policy for SST blocks on this endpoint.
    ///
    /// `Auto` (the default) derives the effective policy from the
    /// [`Durability`] class — see
    /// [`PageEccPolicy::effective_for_durability`]:
    /// * `Durability::Degraded` → ECC **on** (single drive without RAID
    ///   has no array-level redundancy; ECC is the only recovery
    ///   mechanism for an unrecoverable read).
    /// * `Durability::Durable` → ECC **off** (RAID covers bit-rot at the
    ///   array level; disabling Page ECC saves ~5-15% CPU on the read
    ///   path).
    /// * `Durability::Volatile` → ECC **off** (entire endpoint can
    ///   vanish; per-block ECC pointless).
    ///
    /// `ForceOn` / `ForceOff` override the auto rule (operator decision).
    /// `ForceOn` on a `Volatile` endpoint is legal but wasteful — the
    /// engine does NOT reject it; the operator is assumed to know why.
    ///
    /// The encoder/decoder lives in `coordinode-lsm-tree` and is gated
    /// behind a build-time feature flag there. Until the upstream flag
    /// lands, this field is the **config surface only** — flipping it
    /// has no on-disk effect.
    #[serde(default)]
    pub page_ecc: PageEccPolicy,
    /// Strategy for handling writes that would exceed
    /// [`hard_limit_bytes`](Self::hard_limit_bytes). See
    /// [`HardLimitStrategy`]. Default `Reject`.
    #[serde(default)]
    pub hard_limit_strategy: HardLimitStrategy,
    /// Free-form tags for placement rules (`{"zone": "eu-west-1a",
    /// "rack": "r42"}`). Consumed by the cluster-topology / CRUSH layer.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub tags: std::collections::BTreeMap<String, String>,
}

/// Per-block Reed-Solomon ECC policy on the SST block format.
///
/// The effective policy for an endpoint with `PageEccPolicy::Auto` is
/// derived from [`Durability`] at engine open time — see
/// [`Self::effective_for_durability`].
///
/// SST block layout when ECC is enabled (sketch):
///
/// ```text
/// [4 KB user payload] [4 B page xxh3 checksum] [N B Reed-Solomon ECC trailer]
/// ```
///
/// The page xxh3 checksum is **always present** regardless of ECC
/// policy — its byte position is fixed so a reader can verify
/// corruption before deciding whether to attempt ECC recovery.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageEccPolicy {
    /// Derive the effective policy from [`Durability`] at open time.
    /// This is the recommended default — operators rarely need to
    /// override.
    #[default]
    Auto,
    /// ECC always written + verified on this endpoint, regardless of
    /// durability class. Use when a durability-`durable` endpoint backs
    /// hardware known to drop bits silently (operator judgment).
    ForceOn,
    /// ECC never written or expected on this endpoint, regardless of
    /// durability class. Use when CPU is the bottleneck and the
    /// operator accepts the risk on a `degraded` endpoint, or when a
    /// `durable` endpoint is on certified-corruption-proof media and
    /// the auto-on rule changes in a future revision.
    ForceOff,
}

impl PageEccPolicy {
    /// Resolve the effective on/off decision for the given durability.
    ///
    /// The Auto-derive table:
    ///
    /// | durability  | Auto effective | rationale                       |
    /// |-------------|----------------|---------------------------------|
    /// | Durable     | off            | RAID covers bit-rot; CPU savings |
    /// | Degraded    | on             | only recovery mechanism         |
    /// | Volatile    | off            | endpoint can vanish; ECC pointless |
    ///
    /// `ForceOn` and `ForceOff` short-circuit the durability check.
    #[must_use]
    pub fn effective_for_durability(self, durability: Durability) -> bool {
        match self {
            Self::ForceOn => true,
            Self::ForceOff => false,
            Self::Auto => matches!(durability, Durability::Degraded),
        }
    }
}

/// The recovery reserve an endpoint without a configured one keeps: this
/// fraction of its hard limit.
pub const DEFAULT_RECOVERY_RESERVE_DIVISOR: u64 = 16;

/// The recovery reserve of an endpoint with hard limit `limit` and no
/// configured reserve: a [`DEFAULT_RECOVERY_RESERVE_DIVISOR`]th of it.
#[must_use]
pub fn default_recovery_reserve(limit: u64) -> u64 {
    limit / DEFAULT_RECOVERY_RESERVE_DIVISOR
}

/// The smallest hard limit an endpoint is configured with: 8 MiB. Below it
/// the engine's own bounded structures do not fit beside any data at their
/// worst: the journal segment being written (at least 1 MiB, charged twice
/// that while the file system may allocate ahead of it), the sealed one
/// awaiting removal until its tables are flushed (1 MiB), and the flush of
/// the memtable it covers (its data, an eighth more and 128 KiB, charged
/// ahead the same way). Client writes leave 1 MiB of it, more than
/// [`default_recovery_reserve`], as common working room for flushes,
/// compactions and manifests; no one of them is promised its worst case.
/// An empty store takes about 160 KiB. A limit the operator lowers below what
/// the store already holds stays valid down to this minimum and is pending,
/// not refused.
pub const MIN_HARD_LIMIT_BYTES: u64 = 8 << 20;

/// Per-endpoint strategy when a write would push `used_bytes` past the
/// configured `hard_limit_bytes`.
///
/// `Reject` is the default — a write that cannot land here surfaces as
/// a `CapacityExhausted` error so the coordinator can try another
/// endpoint or fail back to the client. `CascadeEvict` instead asks
/// the tier-aware layer to demote SSTs from this endpoint to the next
/// cooler endpoint (per the per-LSM-level routing) and then retry.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardLimitStrategy {
    /// Fail the write with `StorageError::CapacityExhausted`.
    /// Coordinator may retry on a different endpoint per the
    /// tier-fallback policy. Safe default — never moves data on
    /// behalf of the operator.
    #[default]
    Reject,
    /// Trigger a cascade eviction targeting this endpoint when it
    /// crosses the auto-cascade threshold (95% of `hard_limit_bytes`),
    /// then continue with the write. Eviction runs in the background
    /// via the per-LSM-level routing's bottom-level compaction;
    /// individual writes do NOT block on it.
    CascadeEvict,
}

impl EndpointConfig {
    /// Construct an endpoint with required fields. `server` defaults to
    /// `None` (CE single-node); set via [`Self::with_server`] for EE
    /// multi-server. `capacity_bytes` / `hard_limit_bytes` default to `0`
    /// (untracked / no limit). Tags default to empty.
    pub fn new(
        id: impl Into<String>,
        path: impl AsRef<Path>,
        media: Media,
        durability: Durability,
        tier: Tier,
    ) -> Self {
        Self {
            id: id.into(),
            server: None,
            path: path.as_ref().to_path_buf(),
            media,
            durability,
            tier,
            capacity_bytes: 0,
            hard_limit_bytes: 0,
            recovery_reserve_bytes: None,
            page_ecc: PageEccPolicy::default(),
            hard_limit_strategy: HardLimitStrategy::default(),
            tags: std::collections::BTreeMap::new(),
        }
    }

    /// Effective ECC on/off decision for this endpoint, resolving
    /// [`PageEccPolicy::Auto`] against the configured [`Durability`].
    /// See [`PageEccPolicy::effective_for_durability`] for the table.
    #[must_use]
    pub fn is_page_ecc_enabled(&self) -> bool {
        self.page_ecc.effective_for_durability(self.durability)
    }

    /// Set the server identifier (EE multi-server topology).
    pub fn with_server(mut self, server: impl Into<String>) -> Self {
        self.server = Some(server.into());
        self
    }

    /// Set the physical capacity. `0` means untracked.
    pub fn with_capacity_bytes(mut self, capacity_bytes: u64) -> Self {
        self.capacity_bytes = capacity_bytes;
        self
    }

    /// Set the hard limit. `0` means no hard limit.
    pub fn with_hard_limit_bytes(mut self, hard_limit_bytes: u64) -> Self {
        self.hard_limit_bytes = hard_limit_bytes;
        self
    }

    /// Set the recovery reserve inside the hard limit. Client writes leave
    /// at least [`OVER_LIMIT_ALLOWANCE`](crate::engine::footprint::OVER_LIMIT_ALLOWANCE)
    /// whatever the reserve: for flushes and the manifests an open rewrites.
    #[must_use]
    pub fn with_recovery_reserve_bytes(mut self, bytes: u64) -> Self {
        self.recovery_reserve_bytes = Some(bytes);
        self
    }

    /// The recovery reserve in effect: the configured one, or
    /// [`default_recovery_reserve`]; never more than the limit.
    #[must_use]
    pub fn recovery_reserve(&self) -> u64 {
        self.recovery_reserve_bytes
            .unwrap_or(default_recovery_reserve(self.hard_limit_bytes))
            .min(self.hard_limit_bytes)
    }

    /// Insert a tag.
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.insert(key.into(), value.into());
        self
    }

    /// Override the per-block ECC policy. Default is
    /// [`PageEccPolicy::Auto`] — see [`PageEccPolicy`] for the
    /// durability-derived effective decision.
    #[must_use]
    pub fn with_page_ecc(mut self, policy: PageEccPolicy) -> Self {
        self.page_ecc = policy;
        self
    }

    /// Override the hard-limit strategy. Default is
    /// [`HardLimitStrategy::Reject`].
    #[must_use]
    pub fn with_hard_limit_strategy(mut self, strategy: HardLimitStrategy) -> Self {
        self.hard_limit_strategy = strategy;
        self
    }

    /// WAL eligibility predicate: endpoint is eligible to host the standalone WAL iff it offers fast
    /// sequential writes (NVMe/SSD media OR `Hot` tier) AND it is non-volatile.
    /// `HotCache` is **not** eligible — it is a volatile-by-design RAM/NVMe
    /// cache tier and would have failed the non-volatile check anyway; we
    /// keep it out of the "fast" set so the predicate's intent stays clear
    /// (HotCache is for read acceleration, not durable WAL persistence).
    /// Volatile endpoints (RAM, NVMe-as-cache) are rejected because the WAL
    /// must survive process restart by definition.
    pub fn is_wal_eligible(&self) -> bool {
        let fast = self.tier == Tier::Hot || self.media == Media::Nvme || self.media == Media::Ssd;
        let non_volatile = self.durability != Durability::Volatile;
        fast && non_volatile
    }

    /// Oplog eligibility predicate: endpoint is eligible to host oplog segments iff its durability class
    /// guarantees survival of a process restart. `Volatile` is rejected
    /// (segments lost on restart = consensus log lost = data loss). Both
    /// `Durable` and `Degraded` are eligible — `Degraded` is acceptable
    /// here because oplog segments are consensus-replicated across nodes
    /// (single-disk failure on one replica is recoverable from peers).
    pub fn is_oplog_eligible(&self) -> bool {
        matches!(self.durability, Durability::Durable | Durability::Degraded)
    }
}

/// WAL flush policy controlling durability guarantees.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum FlushPolicy {
    /// Fsync after every write batch commit. Highest durability,
    /// highest latency. Required for strict crash safety.
    #[default]
    SyncPerBatch,

    /// Periodic background fsync at the given interval (ms).
    /// Writes between syncs may be lost on crash. Default: 200ms.
    Periodic(u16),

    /// No automatic fsync. Caller must explicitly call `persist()`.
    /// Fastest, but data loss window is unbounded until manual sync.
    Manual,
}

/// How an oplog append is made durable: which call, not when (that is
/// [`FlushPolicy`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncMethod {
    /// Flush through the drive's own write cache: `F_FULLFSYNC` on macOS,
    /// `fdatasync` on Linux, `FlushFileBuffers` on Windows. The same calls
    /// MongoDB's WiredTiger journal makes. An acknowledged write survives a
    /// power loss.
    #[default]
    Full,
    /// `fsync(2)`: the data reaches the drive, which may still hold it in its
    /// volatile cache. On macOS that is much cheaper than [`Self::Full`] and a
    /// power loss can take acknowledged writes; elsewhere it is the same as
    /// [`Self::Full`].
    Fsync,
    /// Every write goes out with `O_DSYNC` (write-through on Windows) and no
    /// separate flush call follows. Durable where the OS honours the flag down
    /// to the medium, which macOS does not.
    OpenDatasync,
    /// An ordering barrier: `F_BARRIERFSYNC` on macOS, at a fraction of
    /// [`Self::Full`]'s cost. The writes reach the medium in the order they
    /// were made, but the drive may still hold the last of them in its cache:
    /// a power loss can take the last milliseconds of acknowledged writes and
    /// never leaves a later one without an earlier one. For a developer
    /// machine; on macOS it does not keep an acknowledged write across a
    /// power loss. Elsewhere the same as [`Self::Full`].
    Barrier,
}

impl SyncMethod {
    /// The sync mode of the LSM trees under an oplog with this method.
    ///
    /// The oplog is purged once a flush returns, so a flushed table must be
    /// at least as durable as the oplog entries it replaces: a full-flush
    /// oplog over plain-fsync tables would lose acknowledged writes to a
    /// power cut on macOS. A tree's own syncs only need to keep its writes in
    /// order (data, then directory, then manifest), which a barrier does at a
    /// fraction of a full flush on macOS (`F_BARRIERFSYNC`; elsewhere a sync
    /// already reaches the medium); the engine flushes the device caches
    /// once, where it promises durability (every explicit flush before the
    /// journal behind it is released).
    pub(crate) fn tree_sync_mode(self) -> lsm_tree::fs::SyncMode {
        match self {
            Self::Full | Self::OpenDatasync | Self::Barrier => lsm_tree::fs::SyncMode::Barrier,
            Self::Fsync => lsm_tree::fs::SyncMode::Normal,
        }
    }
}

/// Compression codec for LSM block compression.
///
/// The architecture specifies lz4 for hot levels (L0-L3) and zstd for cold
/// levels (L4+). The LSM storage supports per-level compression via
/// `CompressionPolicy`, enabling the hot/cold split natively.
///
/// A codec exists only in a build that carries its feature. The default is
/// lz4, or no compression in a build without it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCodec {
    /// No compression. Not recommended for production.
    #[cfg_attr(not(feature = "lz4"), default)]
    None,

    /// LZ4 compression: fast decompression (~3 GB/s), moderate ratio.
    /// Recommended for hot data. Uses `lz4_flex` internally.
    #[cfg(feature = "lz4")]
    #[default]
    Lz4,

    /// Zstd compression at the given level: a markedly better ratio than LZ4
    /// for a slower decode, so it belongs on the cold levels. Pure Rust, no C
    /// library is linked. Build the value with [`CompressionCodec::zstd`],
    /// which checks the level.
    #[cfg(feature = "zstd")]
    Zstd(i32),
}

impl CompressionCodec {
    /// Zstd at `level`, refused unless the table format can store the level
    /// (`-128..=22`: the negative fast levels, 0 for the library default, 1-22).
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] when `level` is outside that range.
    ///
    /// [`StorageError::InvalidConfig`]: crate::error::StorageError::InvalidConfig
    #[cfg(feature = "zstd")]
    pub fn zstd(level: i32) -> Result<Self, crate::error::StorageError> {
        CompressionType::zstd(level)
            .map(|_| Self::Zstd(level))
            .map_err(|e| crate::error::StorageError::InvalidConfig(e.to_string()))
    }

    /// Map to the lsm-tree `CompressionType`.
    pub(crate) fn to_lsm_tree(self) -> CompressionType {
        match self {
            Self::None => CompressionType::None,
            #[cfg(feature = "lz4")]
            Self::Lz4 => CompressionType::Lz4,
            #[cfg(feature = "zstd")]
            Self::Zstd(level) => CompressionType::Zstd(level),
        }
    }
}

/// The codec a namespace names, refused with
/// [`StorageError::InvalidConfig`](crate::error::StorageError::InvalidConfig)
/// when this build does not carry it: another one never takes its place.
impl TryFrom<coordinode_core::namespace::BlockCodec> for CompressionCodec {
    type Error = crate::error::StorageError;

    fn try_from(own: coordinode_core::namespace::BlockCodec) -> Result<Self, Self::Error> {
        use coordinode_core::namespace::BlockCodec;
        match own {
            BlockCodec::None => Ok(Self::None),
            #[cfg(feature = "lz4")]
            BlockCodec::Lz4 => Ok(Self::Lz4),
            #[cfg(feature = "zstd")]
            BlockCodec::Zstd(level) => Self::zstd(level),
            #[cfg(not(all(feature = "lz4", feature = "zstd")))]
            absent => Err(crate::error::StorageError::InvalidConfig(format!(
                "this build does not carry the codec {absent}"
            ))),
        }
    }
}

/// The hot and cold codecs `storage` names itself; `None` for a band that
/// inherits the deployment's.
///
/// # Errors
///
/// [`StorageError::InvalidConfig`](crate::error::StorageError::InvalidConfig)
/// for a codec this build does not carry.
pub(crate) fn namespace_codecs(
    storage: &coordinode_core::namespace::NamespaceStorage,
) -> crate::error::StorageResult<(Option<CompressionCodec>, Option<CompressionCodec>)> {
    Ok((
        storage
            .compression
            .map(CompressionCodec::try_from)
            .transpose()?,
        storage
            .cold_compression
            .map(CompressionCodec::try_from)
            .transpose()?,
    ))
}

/// Per-level compression configuration.
///
/// The LSM storage supports per-level compression via `CompressionPolicy`.
/// This config builds the policy: hot levels use `hot_codec`,
/// cold levels (>= `cold_level_threshold`) use `cold_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionConfig {
    /// Codec for hot levels (L0 to cold_level_threshold - 1). Default: lz4,
    /// or none in a build without the `lz4` feature.
    pub hot_codec: CompressionCodec,

    /// Codec for cold levels (cold_level_threshold and above). Default: zstd at
    /// level 3, or the hot default in a build without the `zstd` feature. Cold
    /// data is read rarely and is most of the bytes on disk, so the ratio wins
    /// there; the hot levels stay on lz4, where decode speed is what a read
    /// pays for.
    pub cold_codec: CompressionCodec,

    /// LSM level at which to switch from hot_codec to cold_codec. Default: 4.
    pub cold_level_threshold: u8,
}

/// Zstd level for the cold levels by default: the library's own default, the
/// knee of its ratio/speed curve.
#[cfg(feature = "zstd")]
const DEFAULT_COLD_ZSTD_LEVEL: i32 = 3;

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            hot_codec: CompressionCodec::default(),
            #[cfg(feature = "zstd")]
            cold_codec: CompressionCodec::Zstd(DEFAULT_COLD_ZSTD_LEVEL),
            #[cfg(not(feature = "zstd"))]
            cold_codec: CompressionCodec::default(),
            cold_level_threshold: 4,
        }
    }
}

impl CompressionConfig {
    /// Build an lsm-tree `CompressionPolicy` from the hot/cold config.
    ///
    /// Generates a per-level vector: hot codec for levels 0..threshold,
    /// cold codec for levels threshold..7 (LSM storage typically has up to 7 levels).
    pub(crate) fn to_compression_policy(self) -> lsm_tree::config::CompressionPolicy {
        let max_levels: u8 = 7;
        let mut levels = Vec::with_capacity(max_levels as usize);
        for level in 0..max_levels {
            if level < self.cold_level_threshold {
                levels.push(self.hot_codec.to_lsm_tree());
            } else {
                levels.push(self.cold_codec.to_lsm_tree());
            }
        }
        lsm_tree::config::CompressionPolicy::new(levels)
    }
}

/// Write-backpressure thresholds.
///
/// Three axes, each with a slowdown and a stop level: the L0 run count of a
/// tree, a partition's or a `STORAGE COLUMNAR` table's (a tall L0 is what
/// spikes read amplification), the pending-compaction byte debt the leveled
/// strategy reports for it, and the memtable bytes every tree of the engine
/// holds unflushed together. Crossing a slowdown level raises the tree's
/// compaction priority and shows up in metrics; crossing a stop level makes
/// the verdict `Stop`, which the commit path (for a partition) or the
/// table's writes (for a table) consult to reject new client writes
/// (retryable) until compaction or flushes catch up. Defaults follow the
/// RocksDB family of stall levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BackpressureLimits {
    /// L0 run count at or above which the verdict is at least slowdown.
    /// Default: 40.
    pub l0_slowdown: usize,
    /// L0 run count at or above which the verdict is stop. Default: 200 — a
    /// deliberately high wall: a DDL burst legitimately creates dozens of
    /// tiny L0 tables between two compaction passes (schema flushes per
    /// statement), and the byte-debt axis carries the real ceiling; the L0
    /// wall exists for pathological runaway only.
    pub l0_stop: usize,
    /// Pending-compaction bytes at or above which the verdict is at least
    /// slowdown (also the debt level that raises compaction priority to
    /// Urgent). Default: 64 GiB.
    pub bytes_slowdown: u64,
    /// Pending-compaction bytes at or above which the verdict is stop.
    /// Default: 256 GiB.
    pub bytes_stop: u64,
    /// Unflushed memtable bytes, summed over every tree of the engine, at or
    /// above which the verdict is at least slowdown. Default: 512 MiB.
    pub memtable_slowdown: u64,
    /// Unflushed memtable bytes, summed over every tree of the engine, at or
    /// above which the verdict is stop: flushes have fallen behind the writes
    /// and memory would otherwise grow without bound. Default: 2 GiB.
    pub memtable_stop: u64,
}

impl Default for BackpressureLimits {
    fn default() -> Self {
        Self {
            l0_slowdown: 40,
            l0_stop: 200,
            bytes_slowdown: 64 * 1024 * 1024 * 1024,
            bytes_stop: 256 * 1024 * 1024 * 1024,
            memtable_slowdown: 512 * 1024 * 1024,
            memtable_stop: 2 * 1024 * 1024 * 1024,
        }
    }
}

impl BackpressureLimits {
    /// The lsm-tree threshold set this configuration maps to. The slowdown
    /// delay cap is informational only (nothing in CoordiNode sleeps on it).
    #[must_use]
    pub fn to_thresholds(&self) -> lsm_tree::BackpressureThresholds {
        lsm_tree::BackpressureThresholds {
            l0_slowdown: Some(self.l0_slowdown),
            l0_stop: Some(self.l0_stop),
            bytes_slowdown: Some(self.bytes_slowdown),
            bytes_stop: Some(self.bytes_stop),
            memtable_slowdown: Some(self.memtable_slowdown),
            memtable_stop: Some(self.memtable_stop),
            max_slowdown: Some(core::time::Duration::from_millis(10)),
        }
    }

    /// The memtable axis alone, which the flush monitor judges as writes fill
    /// the memtables; the compaction monitor judges the others as flushes and
    /// compactions move the tables.
    #[must_use]
    pub(crate) fn memtable_thresholds(&self) -> lsm_tree::BackpressureThresholds {
        lsm_tree::BackpressureThresholds {
            memtable_slowdown: Some(self.memtable_slowdown),
            memtable_stop: Some(self.memtable_stop),
            ..lsm_tree::BackpressureThresholds::OFF
        }
    }
}

/// Configuration for the CoordiNode storage engine.
#[derive(Clone)]
pub struct StorageConfig {
    /// Storage endpoints — one per physical mount point on the local
    /// server. Multi-endpoint is the normal case (40-disk JBODs); the
    /// single-endpoint case is just a one-element vec passed to
    /// [`StorageConfig::with_endpoints`].
    ///
    /// **Configuration surface only:** this field carries the endpoint
    /// list. Concrete placement decisions — per-LSM-level routing
    /// (L0-L1 → NVMe, L4+ → HDD), cascade eviction, WAL/oplog endpoint
    /// routing, page ECC — are made by the placement, capacity, and
    /// redundancy layers consuming this type.
    ///
    /// **Invariant** (checked at engine open): MUST be non-empty.
    pub endpoints: Vec<EndpointConfig>,

    /// Optional custom filesystem backend. When `None`, uses the default
    /// OS filesystem (`StdFs`). Set to `Arc<MemFs>` for in-memory tests.
    pub fs: Option<Arc<dyn lsm_tree::fs::Fs>>,

    /// WAL flush policy. Default: SyncPerBatch.
    pub flush_policy: FlushPolicy,

    /// Per-level compression configuration. Default: lz4 on the hot levels,
    /// zstd from the cold threshold down.
    pub compression: CompressionConfig,

    /// Block cache size in bytes. Default: 64MB.
    pub block_cache_bytes: u64,

    /// Applied commits each derived-index worker (text, vector) holds until
    /// it has folded them. Searches answer those commits' nodes from the
    /// store meanwhile; past this many the queue drops, the worker rebuilds
    /// its indexes from the store, and until it has, searches read the whole
    /// label from the store. Default: 16384.
    pub index_feed_capacity: usize,

    /// Applied commits the text index worker folds in one step, and node
    /// rows one step of its passes writes: what one step holds an index's
    /// write lock for. Default: 256.
    pub text_index_batch: usize,

    /// How often the text index worker retries bringing a text index whose
    /// reader is behind its last write in line, and refolding states whose
    /// fold failed. Searches of such an index are refused meanwhile.
    /// Default: 1000 ms.
    pub text_index_retry_ms: u64,

    /// Whether a read of a temporal node's state from its timeline keeps a
    /// copy of the state under the node's key, which later reads of the same
    /// state take instead of the timeline until a commit changes the node's
    /// timeline. Copies are local and need no consensus; turning them off
    /// leaves every read on the timeline. Default: on.
    pub temporal_node_copies: bool,

    /// Maximum write buffer size in bytes. Default: 64MB.
    pub max_write_buffer_bytes: u64,

    /// Per-partition compression overrides. When set, overrides the
    /// global compression config for the specified partition.
    pub partition_compression: Option<Vec<(Partition, CompressionCodec)>>,

    /// Tiered block cache configuration. When layers are configured,
    /// read path cascades: DRAM (storage built-in) → cache layers → persistent storage.
    pub cache: TieredCacheConfig,

    /// Number of background flush worker threads. Default: 2.
    pub flush_workers: usize,

    /// Maximum age (in seconds) of a non-empty active memtable before it is
    /// rotated regardless of size. Bounds the worst-case window during which
    /// committed mutations may live in volatile memory only — critical at low
    /// or bursty load where the size threshold (`max_write_buffer_bytes`) may
    /// never fire on the larger partitions. Pairs with the cross-partition
    /// oplog purge gate (see `OplogManager::purge_before`) to keep oplog
    /// retention bounded while preserving crash safety.
    ///
    /// Set to `0` to disable the time-based trigger (size-based only).
    /// Default: 30.
    pub max_memtable_age_secs: u64,

    /// Number of background compaction worker threads. Default: 2.
    pub compaction_workers: usize,

    /// L0 run count above which a partition is assigned Urgent compaction priority.
    /// When L0 exceeds this threshold, a write stall is imminent. Default: 8.
    pub compaction_l0_urgent_threshold: usize,

    /// Write-backpressure thresholds fed to every partition tree. The
    /// engine never sleeps on the resulting verdict: the slowdown tier
    /// drives compaction priority and metrics only, and the stop tier is
    /// consulted once per commit to reject new client writes while
    /// compaction catches up (a retryable condition, surfaced with a retry
    /// delay). Raft apply and internal writes are never gated.
    pub backpressure: BackpressureLimits,

    /// Maximum entry bytes per oplog segment before rotation. Default: 64 MB.
    pub oplog_segment_max_bytes: u64,

    /// Maximum number of entries per oplog segment before rotation. Default: 50,000.
    pub oplog_segment_max_entries: u32,

    /// Oplog retention window in seconds. Segments with all entries older than
    /// `now - oplog_retention_secs` are eligible for purge. Default: 7 days.
    pub oplog_retention_secs: u64,

    /// How an oplog append is made durable. Default: [`SyncMethod::Full`].
    pub oplog_sync_method: SyncMethod,

    /// MVCC time-travel retention window in seconds. On an engine whose seqno
    /// is the HLC commit timestamp (every oracle-backed open) the GC watermark
    /// is held back to at least `now - retention_window_secs`, so `AS OF
    /// TIMESTAMP` inside the window always resolves. Live snapshot pins and a
    /// lagging registered consumer can hold it back further, never less.
    /// Runtime-tunable via `StorageEngine::set_retention_window`. Inert on a
    /// counter-seqno engine (no oracle): its seqnos are not a clock.
    /// Default: 5 minutes. Every version of a key written inside the window
    /// is kept, so a long window makes frequently updated keys cost every
    /// read and compaction their whole history.
    pub retention_window_secs: u64,

    /// Ceiling on the invariant claims held by all in-flight attempts on this
    /// node, together.
    ///
    /// A claim is what a mutation says its result depends on, and the guard
    /// table holds one set per attempt until the attempt ends. The bound is
    /// on claims rather than attempts because one statement scanning a large
    /// incident set states many and one adding an edge states few, and what
    /// has to stay bounded under load is the memory. At the ceiling a new
    /// attempt is refused while it can still be retried cheaply, rather than
    /// the table growing with the load.
    ///
    /// The default admits far more than a healthy workload holds at once: a
    /// deployment that reaches it is either running a scan far larger than
    /// this node is sized for, or leaking attempts that never end.
    ///
    /// Runtime-tunable through the engine; restart-free.
    pub max_invariant_claims: usize,

    /// Ceiling on the commits admitted and not yet applied on this node.
    ///
    /// A commit registers the keys it will write before it validates, and
    /// holds that registration until its writes are local state. The table
    /// therefore holds one entry per commit in flight, which is bounded by
    /// concurrency rather than by data size; the ceiling is what stops a
    /// pathological backlog (a stalled replication wait, a flood of writers)
    /// from growing it without limit. At the ceiling a commit is refused
    /// while it can still be retried.
    ///
    /// The default is far above what a healthy node holds at once: reaching
    /// it means commits are not finishing, not that the node is busy.
    pub max_commits_in_flight: usize,

    /// How long a read waits, in milliseconds, for the commits still landing
    /// before it is answered from a view that stops behind them.
    ///
    /// A snapshot must not cover a commit that has not applied, or the reader
    /// sees neither the write nor any sign of it. There are two ways to
    /// honour that: wait for the commit, or step behind it. Waiting keeps the
    /// view fresh and costs the microseconds a commit needs to apply; stepping
    /// behind is instant and hands back a view older than the reader's own
    /// last write, which then conflicts with itself. So the wait comes first
    /// and the step back is the fallback when it expires.
    ///
    /// The default is short because the window it waits on is short. Raising
    /// it trades read latency for freshness under heavy write load; lowering
    /// it to zero is the old behaviour, which measured 59% false conflicts on
    /// keys that were never shared.
    pub snapshot_wait_ms: u64,

    /// The shard whose node rows this engine holds.
    ///
    /// Node keys carry the shard ahead of the id, so a lookup by node id
    /// needs it. The invariant guard is the one place inside the engine that
    /// has to resolve a node from its id alone (a claim names the node, not a
    /// row), and this is where it gets the missing half. The layers above
    /// pass the same value as their statement shard.
    ///
    /// Runtime-settable through the engine, because the handle above is
    /// constructed after the engine is open.
    pub node_shard: u16,

    /// The interval, in milliseconds, at which the journal syncs entries
    /// written under a volatile write concern (`j: memory` / `j: cache`):
    /// the window a crash normally loses. A journaled commit or a table flush
    /// syncs them sooner. A scheduling interval, not a guarantee that a sync
    /// succeeds in time. `0` syncs as soon as the journal's flusher wakes.
    /// Default: 100, MongoDB's `journalCommitIntervalMs`.
    pub volatile_flush_interval_ms: u64,

    /// Unsynced volatile bytes past which the journal syncs without waiting
    /// out [`Self::volatile_flush_interval_ms`]; past sixteen times this, the
    /// writer syncs before it is answered, which bounds the unsynced tail.
    /// Default: 1 MiB, PostgreSQL's `wal_writer_flush_after`.
    pub volatile_flush_bytes: u64,

    /// Records a member journals for itself (its vote, log bounds, index
    /// guards) between compactions of that journal: each compaction flushes
    /// the trees holding such records and drops the segments they cover.
    /// Lower keeps the journal shorter at the cost of more flushes; `0`
    /// compacts after every record, as `1` does. Default: 4096.
    pub local_journal_compact_entries: u64,

    /// The store was gathered into these endpoints from a layout it was not
    /// written under (a checkpoint collects every table into one
    /// directory): the per-level routing it persisted names endpoints this
    /// configuration lacks and is replaced by this configuration's default
    /// on open. Set through the builder of the same name.
    pub relocated: bool,

    /// The store is a copy removed with its owner and cleared after a
    /// crash: nothing written to it is synced. Set through
    /// [`Self::disposable_on`], which gives its trees a filesystem that
    /// syncs nothing.
    pub(crate) disposable: bool,

    /// The store is a cut another one reads what it needs from (a checkpoint,
    /// a received copy): a part of it nobody asks for refuses nothing.
    pub(crate) read_base: bool,

    /// Free space, in bytes, below which every new write is refused before
    /// it reaches the disk, on any filesystem under a durable endpoint. A
    /// write that hit a full disk would fail in an fsync of the consensus
    /// log and stop the node; refusing it first keeps the node serving
    /// reads. Default 1 GiB. Retunable at runtime through the engine.
    pub min_free_bytes: u64,

    /// Free space, in bytes, every durable endpoint's filesystem needs
    /// before refused writes are admitted again; at least `min_free_bytes`.
    /// Default 2 GiB.
    pub resume_free_bytes: u64,

    /// How often, in ms, the background monitor reads free space when
    /// nothing else makes it read sooner: other programs fill the disk too.
    /// It also reads once writes sized for a hard limit have spent half the
    /// room the last reading left above `min_free_bytes`, and every 250 ms
    /// while writes are paused. Writes never read it. Default 10000.
    pub free_space_check_ms: u64,

    /// Bytes per second the background maintenance of this engine (every
    /// compaction and scrub, over every tree together) reads and writes at
    /// most, so it cannot saturate the disk the foreground needs. `0`
    /// leaves it unthrottled. Default: 0. Retunable at runtime through
    /// `StorageEngine::set_maintenance_rate`.
    pub maintenance_bytes_per_sec: u64,

    /// Smoothed read latency, in milliseconds, above which the maintenance
    /// budget backs off (down to 5% of its rate) until the device answers
    /// faster again; it applies only while the budget has a rate. `0` keeps
    /// the budget fixed. Default: 0. Retunable at runtime through
    /// `StorageEngine::set_maintenance_backoff`.
    pub maintenance_backoff_ms: u64,

    /// How every tree's compactions are chosen: leveled, or planned for
    /// query throughput within the maintenance budget. Default: leveled.
    pub compaction_strategy: crate::engine::CompactionStrategyKind,

    /// Bytes per second client writes are held to while a partition is past
    /// its slowdown threshold, so writes slow down before the stop threshold
    /// refuses them. `0` lets them run at full speed until the stop. Default:
    /// 0. Retunable at runtime through `StorageEngine::set_write_slowdown_rate`.
    pub write_slowdown_bytes_per_sec: u64,

    /// Interleaving depth past which a compaction of the vector truth tier
    /// rewrites blob files in key order, so a scan over the vectors (an index
    /// build, a calibration) reads runs of adjacent values instead of
    /// alternating between files. `0` never relocates for locality. Default: 0.
    pub vector_locality_depth: u64,

    /// The most a scan of a tree reads ahead of itself in one request, in
    /// bytes. A scan that misses the block cache reads block by block until
    /// it has read two in a row, then in windows that double from 8 KiB up to
    /// this size; a seek that reads a block or two reads as it would without.
    /// `0` reads nothing ahead. Default: 256 KiB. Retunable at runtime through
    /// `StorageEngine::set_scan_read_ahead`.
    pub scan_read_ahead_bytes: u32,

    /// Size below which the separated values of a blob file share a block,
    /// compressed together: a larger block packs more and makes each point
    /// read of a value in it decode more. `0` compresses every value on its
    /// own. Only blob files written from then on take it. Default: 8 KiB.
    pub blob_block_bytes: u32,

    /// Size above which a separated value is stored in chunks of this many
    /// bytes, each compressed on its own, so a read of part of it decodes
    /// only the chunks the part covers. Held between 4 KiB and 256 MiB. Only
    /// blob files written from then on take it. Default: 256 KiB.
    pub blob_chunk_bytes: std::num::NonZeroU32,

    /// Bytes of the dictionary each zstd blob file builds from its own first
    /// small values: every value then has a frame of its own compressed with
    /// it, so a point read decodes that value alone. `0` builds none, and
    /// small values share blocks instead. Default: 64 KiB.
    pub blob_file_dictionary_bytes: u32,

    /// The first LSM level whose `STORAGE COLUMNAR` column pages are encoded
    /// with a light codec chosen per page; the levels above it keep plain
    /// pages, which a read serves as views of themselves. Default: 3.
    pub columnar_encoded_from_level: u8,
}

impl std::fmt::Debug for StorageConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageConfig")
            .field("endpoints", &self.endpoints)
            .field(
                "fs",
                &if self.fs.is_some() {
                    "custom"
                } else {
                    "default"
                },
            )
            .field("flush_policy", &self.flush_policy)
            .field("compression", &self.compression)
            .field("block_cache_bytes", &self.block_cache_bytes)
            .finish_non_exhaustive()
    }
}

impl StorageConfig {
    /// Construct from an explicit list of endpoints, rejecting a topology
    /// the engine cannot run on. Every caller declares endpoints explicitly:
    /// there is no `::new(path)` shortcut.
    ///
    /// Use this for endpoints that come from outside the program (an
    /// operator's config file); [`Self::with_endpoints`] is the infallible
    /// form for endpoints the code builds itself.
    ///
    /// # Errors
    /// - [`EndpointConfigError::NoEndpoints`]: the list is empty.
    /// - [`EndpointConfigError::EmptyId`] / [`EndpointConfigError::DuplicateId`]:
    ///   ids must be non-empty and unique, because metrics and placement
    ///   rules key by id.
    /// - [`EndpointConfigError::DuplicatePath`]: an endpoint owns its
    ///   directory tree exclusively.
    /// - [`EndpointConfigError::HardLimitAboveCapacity`]: when both are
    ///   set, `hard_limit_bytes <= capacity_bytes` must hold.
    /// - [`EndpointConfigError::ReserveOutsideLimit`]: a recovery reserve
    ///   is part of a hard limit, so `recovery_reserve_bytes` needs one at
    ///   least as large.
    /// - [`EndpointConfigError::NoOplogEndpoint`]: the oplog is the Raft
    ///   log, WAL and CDC source, so it must survive a process restart; at
    ///   least one endpoint must be `Durable` or `Degraded`.
    ///
    /// All other config fields receive their defaults; chain `.with_*`
    /// builders or assign fields directly to customise.
    pub fn try_with_endpoints(endpoints: Vec<EndpointConfig>) -> Result<Self, EndpointConfigError> {
        Self::validate_common(&endpoints)?;
        if !endpoints.iter().any(EndpointConfig::is_oplog_eligible) {
            return Err(EndpointConfigError::NoOplogEndpoint);
        }
        Ok(Self::build(endpoints))
    }

    /// Infallible form of [`Self::try_with_endpoints`] for endpoints the
    /// code builds itself, where an invalid list is a programming error.
    ///
    /// # Panics
    /// On any [`EndpointConfigError`]. Configs with only `Volatile`
    /// endpoints (in-memory tests) use
    /// [`Self::with_endpoints_no_persistence`].
    #[expect(
        clippy::panic,
        reason = "endpoints built by the program itself; operator input goes through try_with_endpoints"
    )]
    pub fn with_endpoints(endpoints: Vec<EndpointConfig>) -> Self {
        Self::try_with_endpoints(endpoints)
            .unwrap_or_else(|e| panic!("invalid StorageConfig endpoints: {e}"))
    }

    /// Construct a StorageConfig **without** the oplog-durability check:
    /// the caller asserts the engine will NOT open Raft (`LogStore`) or the
    /// standalone WAL (`StorageEngine::open_with_wal`).
    ///
    /// Intended for `MemFs`-backed in-memory engines used in unit tests,
    /// migration tools, and pure read-path benchmarks. All other config
    /// validation (id/path uniqueness, hard_limit ≤ capacity) still runs.
    ///
    /// If a caller created via this constructor later opens `LogStore`
    /// or `open_with_wal`, those calls return an
    /// [`EndpointSelectionError`] — the runtime guard catches misuse.
    ///
    /// # Panics
    /// On any [`EndpointConfigError`] other than
    /// [`EndpointConfigError::NoOplogEndpoint`].
    #[expect(
        clippy::panic,
        reason = "in-memory configs built by the program itself, never from operator input"
    )]
    pub fn with_endpoints_no_persistence(endpoints: Vec<EndpointConfig>) -> Self {
        if let Err(e) = Self::validate_common(&endpoints) {
            panic!("invalid StorageConfig endpoints: {e}");
        }
        Self::build(endpoints)
    }

    fn validate_common(endpoints: &[EndpointConfig]) -> Result<(), EndpointConfigError> {
        if endpoints.is_empty() {
            return Err(EndpointConfigError::NoEndpoints);
        }
        let mut seen_ids: std::collections::HashSet<&str> =
            std::collections::HashSet::with_capacity(endpoints.len());
        let mut seen_paths: std::collections::HashSet<&Path> =
            std::collections::HashSet::with_capacity(endpoints.len());
        for ep in endpoints {
            if ep.id.is_empty() {
                return Err(EndpointConfigError::EmptyId {
                    path: ep.path.clone(),
                });
            }
            if !seen_ids.insert(ep.id.as_str()) {
                return Err(EndpointConfigError::DuplicateId { id: ep.id.clone() });
            }
            if !seen_paths.insert(ep.path.as_path()) {
                return Err(EndpointConfigError::DuplicatePath {
                    path: ep.path.clone(),
                    id: ep.id.clone(),
                });
            }
            if ep.capacity_bytes > 0
                && ep.hard_limit_bytes > 0
                && ep.hard_limit_bytes > ep.capacity_bytes
            {
                return Err(EndpointConfigError::HardLimitAboveCapacity {
                    id: ep.id.clone(),
                    hard_limit: ep.hard_limit_bytes,
                    capacity: ep.capacity_bytes,
                });
            }
            if ep.hard_limit_bytes > 0 && ep.hard_limit_bytes < MIN_HARD_LIMIT_BYTES {
                return Err(EndpointConfigError::HardLimitBelowMinimum {
                    id: ep.id.clone(),
                    hard_limit: ep.hard_limit_bytes,
                    minimum: MIN_HARD_LIMIT_BYTES,
                });
            }
            if let Some(reserve) = ep.recovery_reserve_bytes
                && (ep.hard_limit_bytes == 0 || reserve > ep.hard_limit_bytes)
            {
                return Err(EndpointConfigError::ReserveOutsideLimit {
                    id: ep.id.clone(),
                    reserve,
                    hard_limit: ep.hard_limit_bytes,
                });
            }
        }
        Ok(())
    }

    fn build(endpoints: Vec<EndpointConfig>) -> Self {
        // The blob frame sizes start from the tree's own defaults, which it
        // measured; this config only lets an operator move them.
        let blob_frames = lsm_tree::KvSeparationOptions::default();
        Self {
            endpoints,
            fs: None,
            flush_policy: FlushPolicy::default(),
            compression: CompressionConfig::default(),
            block_cache_bytes: 64 * 1024 * 1024,
            index_feed_capacity: 16_384,
            text_index_batch: 256,
            text_index_retry_ms: 1_000,
            temporal_node_copies: true,
            max_write_buffer_bytes: 64 * 1024 * 1024,
            partition_compression: None,
            cache: TieredCacheConfig::default(),
            flush_workers: 2,
            max_memtable_age_secs: 30,
            compaction_workers: 2,
            compaction_l0_urgent_threshold: 8,
            backpressure: BackpressureLimits::default(),
            oplog_segment_max_bytes: 64 * 1024 * 1024,
            oplog_segment_max_entries: 50_000,
            oplog_retention_secs: 7 * 24 * 3600,
            oplog_sync_method: SyncMethod::default(),
            retention_window_secs: 300,
            max_invariant_claims: 100_000,
            max_commits_in_flight: 10_000,
            snapshot_wait_ms: 5,
            node_shard: 0,
            volatile_flush_interval_ms: 100,
            volatile_flush_bytes: 1024 * 1024,
            local_journal_compact_entries: 4096,
            relocated: false,
            disposable: false,
            read_base: false,
            min_free_bytes: crate::engine::space::DEFAULT_MIN_FREE_BYTES,
            resume_free_bytes: crate::engine::space::DEFAULT_RESUME_FREE_BYTES,
            free_space_check_ms: crate::engine::space::DEFAULT_FREE_SPACE_CHECK_MS,
            maintenance_bytes_per_sec: 0,
            maintenance_backoff_ms: 0,
            compaction_strategy: crate::engine::CompactionStrategyKind::Leveled,
            write_slowdown_bytes_per_sec: 0,
            vector_locality_depth: 0,
            scan_read_ahead_bytes: lsm_tree::runtime_config::RuntimeConfig::DEFAULT_SCAN_READ_AHEAD,
            blob_block_bytes: blob_frames.block_size,
            blob_chunk_bytes: blob_frames.chunk_size,
            blob_file_dictionary_bytes: blob_frames.file_dictionary,
            columnar_encoded_from_level: 3,
        }
    }

    /// Builder: open a store gathered into these endpoints from another
    /// layout, replacing its persisted per-level routing with this
    /// configuration's default (the `relocated` field).
    #[must_use]
    pub fn relocated(mut self) -> Self {
        self.relocated = true;
        self
    }

    /// A store whose every table lies in the one directory `dir`, under the
    /// endpoint id a single-directory server uses: how a checkpoint, a
    /// received store or a directory an offline tool reads is opened.
    #[must_use]
    pub fn single_directory(dir: &Path) -> Self {
        Self::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )])
        .relocated()
    }

    /// Builder: attach a custom filesystem backend (e.g. `MemFs` for
    /// in-memory testing). Default backend is the OS filesystem.
    pub fn with_fs(mut self, fs: Arc<dyn lsm_tree::fs::Fs>) -> Self {
        self.fs = Some(fs);
        self
    }

    /// Builder: a store kept only while its owner lives (the `disposable`
    /// field), its trees on `fs` with every sync left out.
    pub(crate) fn disposable_on(mut self, fs: Arc<dyn lsm_tree::fs::Fs>) -> Self {
        self.fs = Some(Arc::new(crate::engine::unsynced_fs::UnsyncedFs::new(fs)));
        self.disposable = true;
        self
    }

    /// The endpoint that keeps what the store is found by: its format marker,
    /// the manifests of its trees, the catalog, the records of unfinished
    /// rebuilds. The first that is not volatile, whatever stands before it:
    /// losing a volatile one loses no data. The first of all where nothing
    /// is kept, in a configuration of volatile endpoints alone.
    #[must_use]
    pub fn primary(&self) -> &EndpointConfig {
        self.endpoints
            .iter()
            .find(|endpoint| endpoint.durability != Durability::Volatile)
            // Every constructor refuses an empty list.
            .unwrap_or(&self.endpoints[0])
    }

    /// Primary data directory: the path of [`Self::primary`].
    ///
    /// Subsystems that need a specific endpoint per their
    /// placement contract (WAL → [`Self::select_wal_endpoint`], oplog →
    /// [`Self::select_oplog_endpoint`], partition trees → per-LSM-level
    /// routing) MUST use those methods rather than `data_dir`.
    pub fn data_dir(&self) -> &Path {
        &self.primary().path
    }

    /// Select the endpoint that hosts the **standalone WAL** for this
    /// instance.
    ///
    /// Picks the first endpoint matching [`EndpointConfig::is_wal_eligible`].
    /// WAL is non-replicated single-file storage; spreading it across
    /// endpoints does not improve throughput (sequential append + fsync
    /// is the bottleneck, not disk parallelism), so deterministic
    /// first-match keeps recovery simple.
    ///
    /// Returns `Err(WalNoEligibleEndpoint)` if no endpoint qualifies —
    /// the caller (typically standalone deployment) must reconfigure
    /// with at least one non-volatile NVMe/SSD/Hot-tier endpoint, or
    /// run without a standalone WAL (Raft-only mode).
    pub fn select_wal_endpoint(&self) -> Result<&EndpointConfig, EndpointSelectionError> {
        self.endpoints
            .iter()
            .find(|ep| ep.is_wal_eligible())
            .ok_or(EndpointSelectionError::NoWalEligible)
    }

    /// When a tree's flushes become durable. A store on an endpoint that can
    /// hold a journal keeps one (its own oplog, or the member-local journal
    /// beside a consensus log that covers the rest), and every write reaches
    /// that journal before a tree: a flush then needs no syncs of its own,
    /// and every point that drops part of a journal or promises a write
    /// first makes the flushes durable at a barrier (the engine's
    /// `flush_memtables` and everything built on it).
    /// A store with no such endpoint has no journal, so its flushes stay
    /// synced.
    pub(crate) fn tree_flush_durability(&self) -> lsm_tree::config::FlushDurability {
        if self.select_oplog_endpoint(0).is_ok() {
            lsm_tree::config::FlushDurability::Deferred
        } else {
            lsm_tree::config::FlushDurability::Synced
        }
    }

    /// Select the endpoint that hosts oplog segments for `shard_id`
    /// (a non-volatile endpoint, so the log survives a restart).
    ///
    /// Round-robin within the oplog-eligible set, keyed by `shard_id`.
    /// CE single-shard with a single oplog-eligible endpoint always
    /// returns that endpoint. Multi-shard EE distributes shards' oplogs
    /// across eligible endpoints by `shard_id % count` — deterministic
    /// per-shard choice survives engine restarts without re-routing.
    ///
    /// Returns `Err(NoOplogEligible)` if no endpoint qualifies. This
    /// condition is rejected at config time by [`Self::with_endpoints`],
    /// so encountering it at runtime indicates a programming error
    /// (e.g., a caller mutated the endpoint list outside the
    /// constructor).
    pub fn select_oplog_endpoint(
        &self,
        shard_id: u32,
    ) -> Result<&EndpointConfig, EndpointSelectionError> {
        let eligible: Vec<&EndpointConfig> = self
            .endpoints
            .iter()
            .filter(|ep| ep.is_oplog_eligible())
            .collect();
        if eligible.is_empty() {
            return Err(EndpointSelectionError::NoOplogEligible);
        }
        // SAFETY: eligible non-empty checked above.
        Ok(eligible[(shard_id as usize) % eligible.len()])
    }

    /// All WAL-eligible endpoints — for recovery scan after a config
    /// change. The active WAL is at [`Self::select_wal_endpoint`]; on
    /// restart, the engine inspects every WAL-eligible endpoint for
    /// orphaned `wal/` directories left by a previous config that
    /// selected a different active endpoint.
    pub fn all_wal_eligible_endpoints(&self) -> Vec<&EndpointConfig> {
        self.endpoints
            .iter()
            .filter(|ep| ep.is_wal_eligible())
            .collect()
    }

    /// All oplog-eligible endpoints — for recovery scan. Active oplog
    /// segments are written to [`Self::select_oplog_endpoint`]; on
    /// restart, the engine scans every oplog-eligible endpoint's
    /// `oplog/<shard_id>/` directory for sealed segments left there
    /// before a config-driven endpoint re-route.
    pub fn all_oplog_eligible_endpoints(&self) -> Vec<&EndpointConfig> {
        self.endpoints
            .iter()
            .filter(|ep| ep.is_oplog_eligible())
            .collect()
    }
}

/// Why a list of endpoints cannot form a [`StorageConfig`]; returned by
/// [`StorageConfig::try_with_endpoints`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EndpointConfigError {
    /// No endpoint was given.
    #[error("StorageConfig requires at least one endpoint")]
    NoEndpoints,
    /// An endpoint has an empty id.
    #[error("EndpointConfig.id must be non-empty (path: {path:?})")]
    EmptyId {
        /// Path of the endpoint without an id.
        path: PathBuf,
    },
    /// Two endpoints share an id.
    #[error("duplicate EndpointConfig.id: {id:?}")]
    DuplicateId {
        /// The repeated id.
        id: String,
    },
    /// Two endpoints share a directory.
    #[error("duplicate EndpointConfig.path: {path:?} (id: {id:?})")]
    DuplicatePath {
        /// The repeated path.
        path: PathBuf,
        /// Id of the second endpoint using it.
        id: String,
    },
    /// An endpoint's hard limit exceeds its declared capacity.
    #[error(
        "EndpointConfig.hard_limit_bytes ({hard_limit}) > capacity_bytes ({capacity}) on {id:?}"
    )]
    HardLimitAboveCapacity {
        /// Id of the endpoint.
        id: String,
        /// Its `hard_limit_bytes`.
        hard_limit: u64,
        /// Its `capacity_bytes`.
        capacity: u64,
    },
    /// An endpoint's hard limit is below [`MIN_HARD_LIMIT_BYTES`]: too small
    /// for what the engine itself holds at its worst, so the store would
    /// refuse writes it could never make room for.
    #[error(
        "EndpointConfig.hard_limit_bytes ({hard_limit}) on {id:?} is below the supported \
         minimum of {minimum} bytes"
    )]
    HardLimitBelowMinimum {
        /// Id of the endpoint.
        id: String,
        /// Its `hard_limit_bytes`.
        hard_limit: u64,
        /// The supported minimum.
        minimum: u64,
    },
    /// An endpoint's recovery reserve lies outside its hard limit: the
    /// reserve is a part of the limit, so it needs one at least as large.
    #[error(
        "EndpointConfig.recovery_reserve_bytes ({reserve}) on {id:?} must lie inside \
         hard_limit_bytes ({hard_limit}, 0 = no limit)"
    )]
    ReserveOutsideLimit {
        /// Id of the endpoint.
        id: String,
        /// Its `recovery_reserve_bytes`.
        reserve: u64,
        /// Its `hard_limit_bytes`.
        hard_limit: u64,
    },
    /// Every endpoint is `Volatile`, so none can hold the oplog.
    #[error(
        "StorageConfig requires at least one oplog-eligible endpoint (durability \
         Durable or Degraded): every endpoint is Volatile, and the oplog must \
         survive a process restart"
    )]
    NoOplogEndpoint,
}

/// Errors returned by [`StorageConfig::select_wal_endpoint`] /
/// [`StorageConfig::select_oplog_endpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointSelectionError {
    /// No endpoint matches WAL eligibility criteria — non-volatile
    /// AND (Hot tier OR NVMe/SSD media).
    NoWalEligible,
    /// No endpoint matches oplog eligibility criteria — durability
    /// must be `Durable` or `Degraded` (rejected at config time, so
    /// runtime occurrence implies a programming bug).
    NoOplogEligible,
}

impl std::fmt::Display for EndpointSelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoWalEligible => write!(
                f,
                "no WAL-eligible endpoint in config (need non-volatile + Hot tier OR Nvme/Ssd media)"
            ),
            Self::NoOplogEligible => write!(
                f,
                "no oplog-eligible endpoint in config (need Durable or Degraded durability)"
            ),
        }
    }
}

impl std::error::Error for EndpointSelectionError {}

impl StorageConfig {
    /// Build an lsm-tree `Config` for one tree of the deployment.
    ///
    /// Each tree opens its own `AnyTree` in the directory its set and
    /// partition name under every endpoint ([`TreeId::dir`]).
    /// - Shared `seqno` generator (oracle or counter) for cross-tree MVCC ordering.
    /// - No compaction filter on any partition: MVCC retention is the merge
    ///   stream's own fold at the watermark each compaction is handed, and a
    ///   user filter that removed rows would mark every install as dropping
    ///   data, raising the read floor to the install and refusing every
    ///   snapshot inside the retention window.
    /// - `PostingListMerge` merge operator on `Adj`.
    /// - `DocumentMerge` merge operator on `Node`.
    /// - KV separation (BlobTree) for the `Blob` partition.
    pub(crate) fn to_tree_config(
        &self,
        tree: TreeId,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
    ) -> lsm_tree::Config {
        self.to_tree_config_with_routing(tree, seqno, None)
    }

    /// As [`Self::to_tree_config`] but with explicit per-LSM-level
    /// endpoint routing. When `routing` is `Some`, the lsm-tree `Config`
    /// is wired with `LevelRoute`s built from the routing — SST files
    /// for each LSM level land at the endpoint chosen for that level.
    /// When `routing` is `None`, the partition uses single-tier
    /// behaviour (all SSTs at the primary endpoint) — the bootstrap
    /// path for the Schema partition and the test path for engines
    /// opened without persistence.
    pub(crate) fn to_tree_config_with_routing(
        &self,
        tree: TreeId,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        routing: Option<&crate::engine::routing::PartitionRouting>,
    ) -> lsm_tree::Config {
        self.tree_config_at(tree.part, &tree.dir(), seqno, routing)
    }

    /// The tree configuration of partition `part` with its tree at the
    /// directory `dir` under every endpoint, which need not be the one this
    /// build places it at: what an offline rewrite of a tree reads and writes
    /// with ([`crate::engine::rebuild::rewrite_tree_values`]).
    pub fn tree_config_at(
        &self,
        part: Partition,
        dir: &Path,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        routing: Option<&crate::engine::routing::PartitionRouting>,
    ) -> lsm_tree::Config {
        let mut config = self.base_tree_config(part, dir, seqno, routing);

        // Merge operators, per partition:
        //
        // - Adj: PostingListMerge — conflict-free edge writes via Add/Remove deltas.
        // - Node: DocumentMerge — path-targeted partial document updates.
        //   Handles both full NodeRecords (0x00 prefix) and DocDelta operands (0x01).
        // - Counter: CounterMerge — atomic i64 increment/decrement.
        if part == Partition::Adj {
            config = config.with_merge_operator(Some(Arc::new(PostingListMerge)));
        } else if part == Partition::Node {
            config = config.with_merge_operator(Some(Arc::new(DocumentMerge)));
        } else if part == Partition::Counter {
            config = config.with_merge_operator(Some(Arc::new(CounterMerge)));
        }

        // Blob partition: key-value separation for large blobs (>= 4KB default).
        // VectorF32 truth tier: 4 KB per 1024d vector fits the
        // "value-dominated row" pattern that KV separation is designed
        // for (segregates large values into a separate file, keeps the
        // main LSM bloom-able and seek-efficient).
        if separates_values(part) {
            let mut separation = lsm_tree::KvSeparationOptions::default()
                .block_size(self.blob_block_bytes)
                .chunk_size(self.blob_chunk_bytes)
                .file_dictionary(self.blob_file_dictionary_bytes);
            // A scan over the vectors (an index build, a calibration) reads
            // them in key order; inserts spread over time interleave them
            // across blob files, which a compaction can rewrite as runs.
            if part == Partition::VectorF32
                && let Some(depth) = std::num::NonZeroU64::new(self.vector_locality_depth)
            {
                separation = separation.relocate_for_locality(depth, VECTOR_LOCALITY_BUDGET);
            }
            config = config.with_kv_separation(Some(separation));
        }
        // The rerank candidates of different searches overlap on a hot set,
        // so the truth tier keeps the vectors it reads in the block cache;
        // large blobs, mostly read once, stay out of it (the engine default)
        // so they do not evict the index and filter blocks of every tree.
        if part == Partition::VectorF32 {
            config = config.blob_cache_fill(lsm_tree::config::BlobCacheFill::Always);
        }

        // Prefix extractor for bloom-accelerated prefix scans. Partitions
        // other than the index one use colon-separated keys (node:, adj:,
        // edgeprop:, etc.); biggest impact on adj: where
        // prefix_scan("adj:KNOWS:out:") is the hot path for graph traversal.
        // Index entries are binary, so their boundaries are decoded instead.
        if part == Partition::Idx {
            config.prefix_extractor(Arc::new(IndexEntryPrefix))
        } else {
            config.prefix_extractor(Arc::new(ColonSeparatedPrefix))
        }
    }

    /// The tree config of `STORAGE COLUMNAR` table `table_id` of namespace
    /// `ns`, built as a partition's: a table holds node rows kept apart, so
    /// it takes the node partition's compression and per-level `routing`
    /// (its levels land on the endpoints the node partition's do, under the
    /// namespace's tables, in one named [`table_file_name`] of the id), with
    /// the engine's sync mode,
    /// filesystem and page ECC.
    ///
    /// [`table_file_name`]: crate::engine::scope::table_file_name
    #[cfg(feature = "columnar")]
    pub(crate) fn to_table_tree_config(
        &self,
        ns: crate::engine::scope::NamespaceId,
        table_id: &str,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        routing: Option<&crate::engine::routing::PartitionRouting>,
    ) -> lsm_tree::Config {
        let dir = crate::engine::scope::Scope::Namespace(ns)
            .dir()
            .join(crate::columnar::TABLES_DIR)
            .join(crate::engine::scope::table_file_name(table_id));
        self.base_tree_config(Partition::Node, &dir, seqno, routing)
            .prefix_extractor(Arc::new(ColonSeparatedPrefix))
    }

    /// The per-level data-block compression of namespace `storage`'s `part`
    /// tree: for each level, the namespace's codec of that level's band (hot
    /// below `cold_level_threshold`, cold at and above it) when it sets one,
    /// else the deployment's for the partition (its override, else the hot
    /// or cold codec).
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a codec this build does not carry.
    ///
    /// [`StorageError::InvalidConfig`]: crate::error::StorageError::InvalidConfig
    pub(crate) fn namespace_compression_policy(
        &self,
        part: Partition,
        storage: &coordinode_core::namespace::NamespaceStorage,
    ) -> crate::error::StorageResult<lsm_tree::config::CompressionPolicy> {
        let (own_hot, own_cold) = namespace_codecs(storage)?;
        let overridden = self
            .partition_compression
            .as_ref()
            .and_then(|overrides| overrides.iter().find(|&&(p, _)| p == part))
            .map(|&(_, codec)| codec);
        Ok(CompressionConfig {
            hot_codec: own_hot.or(overridden).unwrap_or(self.compression.hot_codec),
            cold_codec: own_cold
                .or(overridden)
                .unwrap_or(self.compression.cold_codec),
            cold_level_threshold: self.compression.cold_level_threshold,
        }
        .to_compression_policy())
    }

    /// Whether a tree routed by `routing` starts writing a table out while
    /// writing it (a request every megabyte), decided by the medium its
    /// flushes land on, the endpoint of level 0: a solid-state device takes
    /// the spread-out writes ahead of the table's sync and finishes a flush
    /// sooner; a spinning one waits on each request, and finishes it sooner
    /// with the single sync alone.
    pub(crate) fn writes_back_early(
        &self,
        routing: Option<&crate::engine::routing::PartitionRouting>,
    ) -> bool {
        let flush_endpoint = routing
            .and_then(|routing| routing.levels.get(&0))
            .unwrap_or(&self.primary().id);
        !self
            .endpoints
            .iter()
            .find(|endpoint| endpoint.id == *flush_endpoint)
            .is_some_and(|endpoint| endpoint.media == Media::Hdd)
    }

    /// What a tree config under `dir` (relative to each endpoint) shares
    /// across trees: `part`'s compression (its override, else the global
    /// policy), sync mode, filesystem, per-level `routing` and page ECC.
    fn base_tree_config(
        &self,
        part: Partition,
        dir: &Path,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        routing: Option<&crate::engine::routing::PartitionRouting>,
    ) -> lsm_tree::Config {
        // Build compression policy: partition-level override or global.
        let compression_policy = match self
            .partition_compression
            .as_ref()
            .and_then(|overrides| overrides.iter().find(|&&(p, _)| p == part))
        {
            Some(&(_, codec)) => lsm_tree::config::CompressionPolicy::all(codec.to_lsm_tree()),
            None => self.compression.to_compression_policy(),
        };

        // The lsm-tree primary `Config.path` lives at the primary
        // endpoint, which hosts the tree's manifest. SST files
        // land at per-level paths derived from `routing`: L0-L1 on the hot
        // endpoint, L2-L3 on warm, L4-L6 on cold. Levels routed to the
        // primary endpoint fall through to `Config.path` (no explicit
        // `LevelRoute` emitted).
        //
        // When `routing` is `None` (the bootstrap case: the Schema
        // partition, tests using `with_endpoints_no_persistence`), the
        // tree stays single-tier on the primary endpoint.
        let primary = self.primary();
        let mut config = lsm_tree::Config::new_with_generators(
            primary.path.join(dir),
            Arc::clone(&seqno),
            Arc::clone(&seqno), // visible_seqno = seqno: all writes immediately visible
        )
        .data_block_compression_policy(compression_policy)
        .sync_mode(self.oplog_sync_method.tree_sync_mode())
        .flush_durability(self.tree_flush_durability())
        // A power cut mid-append tears the manifest edit log's last record,
        // which was never acknowledged: roll it back and open at the durable
        // prefix, rather than rebuild the manifest from the tables (which
        // drops in-flight edits and the tree's retention floor).
        .manifest_recovery_mode(
            lsm_tree::config::ManifestRecoveryMode::TolerateCorruptedTailRecords,
        );

        // Custom filesystem backend (e.g., MemFs for in-memory tests)
        let fs_for_routes: Arc<dyn lsm_tree::fs::Fs> = if let Some(ref fs) = self.fs {
            config = config.with_shared_fs(Arc::clone(fs));
            Arc::clone(fs)
        } else {
            Arc::new(lsm_tree::fs::StdFs)
        };

        config = config.writeback_bytes(if self.writes_back_early(routing) {
            EARLY_WRITEBACK_BYTES
        } else {
            0
        });

        // Wire per-LSM-level endpoint routing into lsm-tree config.
        if let Some(routing) = routing {
            let routes = routing.to_level_routes(
                &self.endpoints,
                dir,
                &primary.id,
                Arc::clone(&fs_for_routes),
            );
            if !routes.is_empty() {
                config = config.level_routes(routes);
            }
        }

        // Per-block Reed-Solomon page ECC. The lsm-tree
        // flag is per-tree, but the ECC policy is per-endpoint, and a
        // tree's levels can span endpoints of different durability via
        // routing. Take the most-protective decision: enable ECC for the
        // tree if ANY endpoint it spans requires it (`Degraded` under
        // Auto, or `ForceOn`). Over-protecting a `Durable` level is just
        // spare parity bytes; under-protecting a `Degraded` one would
        // lose the only in-place recovery mechanism.
        //
        // Build-time gated: without the `page_ecc` feature the codec is
        // absent from lsm-tree, so we must not request it (open would
        // return `PageEccUnsupported`). Off-by-default is the accepted
        // pre-freeze state — the page xxh3 checksum is always present
        // regardless, only the Reed-Solomon trailer is gated.
        #[cfg(feature = "page_ecc")]
        {
            let ecc_required = self
                .endpoints
                .iter()
                .any(EndpointConfig::is_page_ecc_enabled);
            config = config.page_ecc(ecc_required);
        }

        config
    }
}

/// How much of a table a flush onto solid-state media writes before asking
/// the kernel to start writing it out. Measured on NVMe with 64 MiB flushes
/// of large values: a mebibyte finished a flush in 0.83 of RocksDB's time,
/// none in 0.91-0.97.
const EARLY_WRITEBACK_BYTES: u64 = 1 << 20;

/// What relocating vector blob files for locality may cost a compaction, as a
/// share of the bytes it writes anyway: half again at most.
const VECTOR_LOCALITY_BUDGET: f32 = 0.5;

/// Whether `part` keeps its large values in blob files beside its tables.
pub(crate) fn separates_values(part: Partition) -> bool {
    matches!(part, Partition::Blob | Partition::VectorF32)
}

/// Extracts prefixes at each ':' separator boundary for bloom filter indexing.
///
/// For key `adj:KNOWS:out:100`, yields: `adj:`, `adj:KNOWS:`, `adj:KNOWS:out:`
///
/// Enables bloom-based table skipping during prefix scans. Without this,
/// a prefix_scan("adj:KNOWS:out:") reads ALL tables in the adj partition.
/// With it, tables whose bloom filter doesn't match the prefix are skipped O(1).
pub(crate) struct ColonSeparatedPrefix;

impl lsm_tree::PrefixExtractor for ColonSeparatedPrefix {
    #[expect(clippy::unnecessary_literal_bound, reason = "the trait's signature")]
    fn name(&self) -> &str {
        "coordinode.colon"
    }

    fn prefixes<'a>(&self, key: &'a [u8]) -> Box<dyn Iterator<Item = &'a [u8]> + 'a> {
        Box::new(colon_prefixes(key))
    }
}

fn colon_prefixes(key: &[u8]) -> impl Iterator<Item = &[u8]> {
    key.iter()
        .enumerate()
        .filter(|(_, b)| **b == b':')
        .map(move |(i, _)| &key[..=i])
}

/// The index partition's extractor: an entry's generation prefix and, for a
/// non-unique entry, the prefix through its value tuple, both found by
/// decoding the entry ([`coordinode_core::index::encoding::entry_scan_prefixes`])
/// rather than by a separator byte the generation number or a value may
/// hold. The partition's other keys (its in-band coverage records) keep the
/// colon boundaries.
pub(crate) struct IndexEntryPrefix;

impl lsm_tree::PrefixExtractor for IndexEntryPrefix {
    #[expect(clippy::unnecessary_literal_bound, reason = "the trait's signature")]
    fn name(&self) -> &str {
        "coordinode.index-entry"
    }

    fn prefixes<'a>(&self, key: &'a [u8]) -> Box<dyn Iterator<Item = &'a [u8]> + 'a> {
        match coordinode_core::index::encoding::entry_scan_prefixes(key) {
            Some(prefixes) => Box::new(prefixes),
            None => Box::new(colon_prefixes(key)),
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
