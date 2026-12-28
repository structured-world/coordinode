//! Unified server configuration facade.
//!
//! `ServerConfig` is the single in-code source and gate for every tunable: the
//! rest of the binary reads settings only from a resolved `ServerConfig`, never
//! from raw CLI flags or env directly. It is resolved by layering, lowest to
//! highest precedence:
//!
//! 1. Built-in defaults ([`ServerConfig::default`]).
//! 2. The YAML config file (`--config <path>`), if given.
//! 3. Command-line flag overrides ([`CliOverrides`]).
//!
//! So the command line overrides the config file, which overrides the defaults.
//!
//! Not every knob gets a CLI flag. The CLI carries only bootstrap-critical
//! settings (bind addresses, node id, data
//! dir, mode, peers, `--config`) — the argv length is OS-bounded (`ARG_MAX`).
//! Fine tunables live in the YAML config file only: add such a knob to
//! `ServerConfig` (+ its default) and the packaged `coordinode.conf`, and skip
//! `CliOverrides` / `apply_overrides`. A knob that also gets a CLI flag (the
//! bootstrap-critical ones) is the one added in all three places.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

use coordinode_core::txn::command::StatementTimeout;
use coordinode_storage::engine::config::{
    CompressionCodec, Durability, EndpointConfig, EndpointConfigError, Media, StorageConfig,
    SyncMethod, Tier,
};
use coordinode_storage::engine::partition::Partition;
use serde::Deserialize;

use super::statement_defaults::{
    ReadConcernSetting, ReadPreferenceSetting, StatementDefaults, WriteConcernSetting,
};

/// Storage topology: the physical endpoints this node manages.
///
/// An endpoint is one mount point with its own media, durability class, tier,
/// capacity, and per-block ECC policy (see [`EndpointConfig`]).
/// Declaring more than one endpoint is the multi-disk case (CoordiNode runs
/// against 40-disk JBODs routinely); the per-LSM-level placement, cascade
/// eviction, and WAL/oplog routing across them are driven by the storage layer
/// that consumes this list.
///
/// Empty (the default) means "derive a single endpoint from `data_dir`": a
/// durable HDD warm-tier endpoint named `default` rooted at the configured
/// data directory. This keeps the common single-disk deployment a one-liner
/// (`data_dir`) while letting a production operator declare the full topology
/// explicitly in the config file. Because a topology is a list of structured
/// records, it lives in the YAML config file only; the `--data` command-line
/// flag configures the single-endpoint case (and overrides any file topology,
/// see [`ServerConfig::apply_overrides`]).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorageTopology {
    /// Explicit endpoint list. Empty = derive a single durable HDD warm-tier
    /// endpoint rooted at [`ServerConfig::data_dir`].
    pub endpoints: Vec<EndpointConfig>,
    /// Write-backpressure thresholds (L0 height and pending-compaction byte
    /// debt, each with a slowdown and a stop level). Slowdown raises
    /// compaction priority and metrics only; Stop rejects new client writes
    /// at commit with a retryable error until compaction catches up. Nothing
    /// ever sleeps on the verdict.
    #[serde(default)]
    pub backpressure: coordinode_storage::engine::config::BackpressureLimits,
    /// The oplog (Raft log, or the embedded journal of a standalone node):
    /// segment rotation, retention and how an append is made durable.
    #[serde(default)]
    pub oplog: OplogSettings,
    /// Block compression of the storage partitions' tables.
    #[serde(default)]
    pub compression: CompressionSettings,
}

/// Block compression of the storage partitions, from the config file; an
/// unset key keeps the engine default (lz4 on the hot levels, zstd level 3
/// from level 4 down). A table keeps the codec it was written with, so a
/// change reaches existing data as compaction rewrites it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "CompressionFile")]
pub struct CompressionSettings {
    /// Codec of the levels above `cold_level_threshold`.
    pub hot: Option<CompressionCodec>,
    /// Codec of `cold_level_threshold` and the levels below it.
    pub cold: Option<CompressionCodec>,
    /// First level that takes the cold codec (`0..=7`).
    pub cold_level_threshold: Option<u8>,
    /// Partitions compressed with one codec at every level instead.
    pub partitions: Vec<(Partition, CompressionCodec)>,
}

/// `storage.compression` as written in the file.
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct CompressionFile {
    hot: Option<CodecFile>,
    cold: Option<CodecFile>,
    cold_level_threshold: Option<u8>,
    partitions: BTreeMap<String, CodecFile>,
}

/// One codec as written in the file: `{ codec: zstd, level: 19 }`.
#[derive(Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
struct CodecFile {
    codec: CodecName,
    level: Option<i32>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum CodecName {
    None,
    Lz4,
    Zstd,
}

/// The election and heartbeat timing a group runs, as written in the file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElectionProfile {
    /// Servers in one rack or data centre: a failover within a second.
    #[default]
    Rack,
    /// Machines that sleep and roam: a leader is given tens of seconds
    /// before its group replaces it.
    PersonalFleet,
}

/// When this member stands for election, as written in the file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElectionStanding {
    /// As soon as its election timeout expires.
    #[default]
    Ordinary,
    /// Only once every other member could have: it leads when no other
    /// member can win, and hands the lead back once another has caught up.
    Last,
}

/// Who the client sessions of the gRPC port act as, as written in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientAccessSetting {
    /// Every session acts as the principal its credentials prove (a verified
    /// client certificate or an API key) and does no tenant work without
    /// one; the namespace ACL decides what it may do.
    Principals,
    /// Every caller that reaches the port acts with full trust: one trust
    /// domain, no isolation between callers. For a loopback, development or
    /// isolated trusted-network deployment only.
    Trusted,
}

impl std::str::FromStr for ClientAccessSetting {
    type Err = String;

    /// The value as the file and `--client-access` spell it.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "principals" => Ok(Self::Principals),
            "trusted" => Ok(Self::Trusted),
            other => Err(format!(
                "client access is `principals` or `trusted`, not `{other}`"
            )),
        }
    }
}

/// An API key clients may authenticate with: the SHA-256 of the key, never
/// the key, and the principal it names. Replacing a key keeps its principal:
/// the new key's digest is written with the same subject and trust scope.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiKeySetting {
    /// The SHA-256 of the key, 64 lowercase or uppercase hex digits.
    pub sha256: String,
    /// The principal's subject, as the namespace ACL names it.
    pub subject: String,
    /// The principal's trust scope, as the namespace ACL names it.
    pub trust_scope: String,
}

/// What ends an idle interactive transaction, as written in the file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeoutOutcomeSetting {
    /// It is rolled back.
    #[default]
    Rollback,
    /// It is committed under the operation its start named.
    Commit,
}

impl From<TimeoutOutcomeSetting> for coordinode_core::txn::command::TimeoutOutcome {
    fn from(setting: TimeoutOutcomeSetting) -> Self {
        match setting {
            TimeoutOutcomeSetting::Rollback => Self::Rollback,
            TimeoutOutcomeSetting::Commit => Self::Commit,
        }
    }
}

/// Zstd level when the file names zstd without one: the library's default.
const DEFAULT_ZSTD_LEVEL: i32 = 3;

impl CodecFile {
    fn resolve(self, key: &str) -> Result<CompressionCodec, String> {
        match (self.codec, self.level) {
            (CodecName::None, None) => Ok(CompressionCodec::None),
            (CodecName::Lz4, None) => Ok(CompressionCodec::Lz4),
            (CodecName::Zstd, level) => CompressionCodec::zstd(level.unwrap_or(DEFAULT_ZSTD_LEVEL))
                .map_err(|e| format!("{key}: {e}")),
            (CodecName::None | CodecName::Lz4, Some(_)) => {
                Err(format!("{key}: a level is only meaningful for zstd"))
            }
        }
    }
}

impl TryFrom<CompressionFile> for CompressionSettings {
    type Error = String;

    fn try_from(file: CompressionFile) -> Result<Self, String> {
        // Levels run 0..=6, so 7 puts every level on the hot codec.
        if let Some(threshold) = file.cold_level_threshold
            && threshold > 7
        {
            return Err(format!(
                "storage.compression.cold_level_threshold: {threshold} is past the last level (7)"
            ));
        }
        let mut partitions = Vec::with_capacity(file.partitions.len());
        for (name, codec) in file.partitions {
            let partition = Partition::all()
                .iter()
                .copied()
                .find(|p| p.name() == name)
                .ok_or_else(|| {
                    let known: Vec<&str> = Partition::all().iter().map(|p| p.name()).collect();
                    format!(
                        "storage.compression.partitions: unknown partition '{name}' (known: {})",
                        known.join(", ")
                    )
                })?;
            partitions.push((
                partition,
                codec.resolve(&format!("storage.compression.partitions.{name}"))?,
            ));
        }
        Ok(Self {
            hot: file
                .hot
                .map(|c| c.resolve("storage.compression.hot"))
                .transpose()?,
            cold: file
                .cold
                .map(|c| c.resolve("storage.compression.cold"))
                .transpose()?,
            cold_level_threshold: file.cold_level_threshold,
            partitions,
        })
    }
}

/// Oplog settings from the config file; an unset key keeps the engine default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OplogSettings {
    /// Bytes of entries per segment before it rotates (`None` = 64 MiB).
    pub segment_max_bytes: Option<NonZeroU64>,
    /// Entries per segment before it rotates (`None` = 50000).
    pub segment_max_entries: Option<NonZeroU32>,
    /// Age in seconds past which a segment may be purged, when nothing else
    /// still needs it (`None` = 7 days).
    pub retention_secs: Option<u64>,
    /// How an append is made durable: `full`, `fsync` or `open_datasync`
    /// (`None` = `full`).
    pub sync_method: Option<SyncMethod>,
    /// The longest a standalone node's journal leaves an entry written under
    /// the memory or cache write concern unsynced, in milliseconds: the
    /// window a crash can lose (`None` = 100, `0` = sync as soon as the
    /// flusher wakes). A Raft log syncs every batch as it comes; there these
    /// concerns only answer before the sync.
    pub volatile_flush_interval_ms: Option<u64>,
    /// Unsynced volatile bytes past which the journal syncs without waiting
    /// out the interval; past sixteen times this the writer syncs before it
    /// is answered (`None` = 1 MiB, `0` = every volatile write syncs).
    pub volatile_flush_bytes: Option<u64>,
    /// Records the node journals for itself between compactions of its
    /// member-local journal (`None` = 4096). Zero is refused.
    pub local_journal_compact_entries: Option<NonZeroU64>,
}

/// The identity a node with peers proves on the inter-node channel, and the
/// trust it verifies its peers under (the X.509-SVID profile). Inter-node
/// traffic is always mutually authenticated; there is no plaintext peer
/// channel. Every file is read again on a reload.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeIdentitySettings {
    /// PEM certificate chain of the node, leaf first: an X.509-SVID with
    /// exactly one SPIFFE ID URI SAN. It may carry DNS names as well, for
    /// clients verifying the server by host name.
    pub cert: String,
    /// PEM private key of the certificate.
    pub key: String,
    /// Trust bundle per SPIFFE trust domain: the domain, and the PEM file of
    /// the CA certificates that issue its identities. A peer is trusted only
    /// under its own domain's bundle.
    pub trust_bundles: BTreeMap<String, String>,
    /// The deployment this node belongs to, 32 hexadecimal digits, as the
    /// cluster status reports it. Required to join; on the first node of a
    /// new deployment leave it unset and one is chosen.
    #[serde(default)]
    pub deployment: Option<String>,
    /// Members a joining node learns its group's membership from, each with
    /// the identity it must prove. Required to join.
    #[serde(default)]
    pub enroll_from: Vec<PeerEntry>,
}

/// A peer node: where to find it and the identity it must prove there.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerEntry {
    /// Where the peer listens, `host:port`.
    pub addr: String,
    /// The SPIFFE ID it proves.
    pub identity: String,
}

/// Errors from loading the YAML config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The config file path could not be read.
    #[error("failed to read config file '{0}': {1}")]
    Read(String, std::io::Error),
    /// The config file contents are not valid YAML / have unknown keys.
    #[error("failed to parse config file '{0}': {1}")]
    Parse(String, String),
    /// A size in MiB whose byte count does not fit the machine's integers.
    #[error("{key} = {mib} MiB is too large to express in bytes")]
    SizeTooLarge { key: &'static str, mib: u64 },
}

/// The MiB-denominated settings, converted to bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteSizes {
    /// `cache_size_mb` in bytes (`None` = engine default).
    pub cache_bytes: Option<u64>,
    /// `write_buffer_mb` in bytes (`None` = engine default).
    pub write_buffer_bytes: Option<u64>,
    /// `max_request_size_mb` in bytes.
    pub max_request_bytes: usize,
    /// `maintenance_mb_per_sec` in bytes per second (`None` = unthrottled).
    pub maintenance_bytes_per_sec: Option<u64>,
    /// `write_slowdown_mb_per_sec` in bytes per second (`None` = full speed
    /// until the stop threshold).
    pub write_slowdown_bytes_per_sec: Option<u64>,
}

const MIB: u64 = 1024 * 1024;

fn mib_to_bytes(key: &'static str, mib: u64) -> Result<u64, ConfigError> {
    mib.checked_mul(MIB)
        .ok_or(ConfigError::SizeTooLarge { key, mib })
}

/// Resolved server configuration — the single gate every subsystem reads from.
///
/// Deserialized from YAML with per-field defaults, so a partial config file
/// only overrides the keys it sets. Unknown keys are rejected so typos surface
/// instead of being silently ignored.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Operational mode (`full`; `compute` / `storage` require coordinode-ee).
    pub mode: String,
    /// Numeric node id for this instance.
    pub node_id: u64,
    /// gRPC listen address (native API + inter-node Raft).
    pub grpc_addr: String,
    /// Address advertised to peers (defaults to `grpc_addr` when unset).
    pub advertise_addr: Option<String>,
    /// HTTP/REST listen address.
    pub rest_addr: String,
    /// Ops/metrics listen address.
    pub ops_addr: String,
    /// PostgreSQL wire-protocol listen address. `None` (default) disables the
    /// Postgres frontend; set it (e.g. `127.0.0.1:7085`) to accept SQL over the
    /// Postgres wire protocol. Trust authentication only — bind to a trusted
    /// interface.
    pub pg_addr: Option<String>,
    /// Data directory. Used by the consensus log, CDC, and the single-endpoint
    /// storage desugar when `storage.endpoints` is empty.
    pub data_dir: String,
    /// Physical storage topology (multi-endpoint). Empty = single endpoint
    /// derived from `data_dir`. See [`StorageTopology`].
    pub storage: StorageTopology,
    /// Cluster peer addresses (empty = standalone single-node).
    pub peers: Vec<String>,
    /// How long a membership change (join, promotion, decommission) waits for
    /// the previous one to commit before it is refused, in seconds (`None` = 30).
    pub membership_change_timeout_secs: Option<u64>,
    /// How many log entries a joining member may still lack when it is
    /// promoted from learner to voter (`None` = 1000). A member that has not
    /// answered at all is never promoted, whatever this says.
    pub join_readiness_lag_entries: Option<u64>,
    /// How long a join may take to catch the new member up before it fails,
    /// in seconds (`None` = 1800).
    pub join_timeout_secs: Option<NonZeroU64>,
    /// How long the start waits for a node that is its group's only voter to
    /// lead and apply its log, in seconds (`None` = 10).
    pub sole_voter_ready_timeout_secs: Option<NonZeroU64>,
    /// Entries applied since the last Raft snapshot that trigger the next
    /// (`None` = 10000).
    pub raft_snapshot_entries: Option<NonZeroU64>,
    /// Bytes the Raft log grows by since the last snapshot that trigger the
    /// next (`None` = 256 MiB).
    pub raft_snapshot_log_bytes: Option<NonZeroU64>,
    /// Shortest time between two Raft snapshots the log size asks for, in
    /// seconds (`None` = 60). Time alone never takes a snapshot.
    pub raft_snapshot_min_interval_secs: Option<NonZeroU64>,
    /// Commands that run on this member at once, its own clients' and the
    /// ones its peers route here together (`None` = 512). One past it waits
    /// for a slot within its time, or is refused before it runs when no
    /// waiting place is left.
    pub commands_max: Option<NonZeroUsize>,
    /// Commands of one session that run at once: a client's session or a
    /// peer's routing session (`None` = 256). As many more of one session
    /// may wait.
    pub session_commands_max: Option<NonZeroUsize>,
    /// Commands waiting for a slot on this member at once (`None` = 512;
    /// zero refuses every command past the slots at once).
    pub waiting_commands_max: Option<usize>,
    /// Frames of a routed statement's answer sent ahead of the peer taking
    /// them (`None` = 4).
    pub routed_frames_ahead: Option<NonZeroU32>,
    /// Encoded size a batch of a routed statement's rows grows to before it
    /// is sent (`None` = 1 MiB).
    pub routed_row_batch_bytes: Option<NonZeroUsize>,
    /// The group's election timing profile: `rack` (a failover within a
    /// second) or `personal_fleet` (a leader is given tens of seconds).
    pub election_profile: ElectionProfile,
    /// Replaces the profile's heartbeat interval, in milliseconds.
    pub election_heartbeat_ms: Option<NonZeroU64>,
    /// Replaces the profile's shortest election timeout, in milliseconds.
    pub election_timeout_min_ms: Option<NonZeroU64>,
    /// Replaces the profile's longest election timeout, in milliseconds.
    pub election_timeout_max_ms: Option<NonZeroU64>,
    /// When this member stands for election: `ordinary`, or `last` for a
    /// member that should lead only when no other can.
    pub election_preference: ElectionStanding,
    /// How long the planner's storage statistics are reused before they are
    /// read again, in seconds (`None` = 60). A read that fails is remembered
    /// for the same time.
    pub planner_stats_ttl_secs: Option<u64>,
    /// Statements running at least this long, in milliseconds, are logged
    /// with their text (`None` = 100; 0 logs every statement).
    pub slow_query_ms: Option<u64>,
    /// Whether every statement's run is recorded for the query advisor
    /// (statistics, last plan, N+1 detection). Off, statements run without
    /// advisor work and only an explicit EXPLAIN SUGGEST advises.
    pub auto_advisory: bool,
    /// How long a query waits for a vector index still being built, under
    /// the `block` policy, when it names no bound of its own, in milliseconds
    /// (`None` = 30000). A query's `vector_build_wait` hint overrides it.
    pub vector_build_wait_ms: Option<u64>,
    /// Memory limit of each statement, in MiB (`None` = 256): what its
    /// operators, access paths and buffered results may hold at once. At most
    /// the 4096 MiB administrative ceiling; a session's
    /// `SET query_memory_limit_mb` or a request's `query_memory_limit_mb`
    /// names another, never past the ceiling.
    pub query_memory_limit_mb: Option<u64>,
    /// Bytes of replaced neighbour lists each vector index lets wait for
    /// reclamation before its writers hold off until running searches finish
    /// (`None` = 256 MiB).
    pub vector_retired_bytes_budget: Option<u64>,
    /// Index builds this node fills at once (`None` = 2); the others wait
    /// for a seat with their builds accepted.
    pub index_build_max_running: Option<std::num::NonZeroUsize>,
    /// How long an index build waits for the transactions opened before its
    /// index to end before it fails, in seconds (`None` = 60).
    pub index_build_older_transactions_wait_secs: Option<u64>,
    /// The most stored node rows a commit reads to prove a value it takes in
    /// a unique index still being built free (`None` = 100000); past it the
    /// write is refused as unresolved.
    pub index_build_unique_read_limit: Option<u64>,
    /// How long a statement or call creating an index waits for its build
    /// when it names no bound, in seconds (`None` = 60); past it, it returns
    /// with the build still running and its operation.
    pub index_build_statement_wait_secs: Option<u64>,
    /// How often every B-tree index is checked against its records even
    /// when nothing reported it wrong, in seconds (`None` = 86400; `0` checks
    /// only on reports and requests).
    pub index_check_interval_secs: Option<u64>,
    /// The most repairs one commit of an index check writes (`None` = 512).
    pub index_check_repair_batch: Option<std::num::NonZeroUsize>,
    /// Memory an index check pass holds its expected entries in before it
    /// spills sorted runs to scratch files under the data directory, in MiB
    /// (`None` = 64).
    pub index_check_memory_mb: Option<std::num::NonZeroUsize>,
    /// The most disagreements an index check repairs entry by entry before
    /// it rebuilds the index into a fresh generation (`None` = 10000).
    pub index_check_max_repairs: Option<u64>,
    /// Stored node rows one commit places in the indexes while a change of
    /// what a type implies is proved (`None` = 512).
    pub index_implication_page: Option<std::num::NonZeroUsize>,
    /// Index entries one commit moves back into an index's own entries once
    /// such a change concluded (`None` = 512).
    pub index_fold_page: Option<std::num::NonZeroUsize>,
    /// Memory, in MiB, one commit of such placement or folding may hold: the
    /// rows it reads and the writes it stages (`None` = 64). A page that does
    /// not fit is halved and tried again.
    pub index_maintenance_page_mb: Option<std::num::NonZeroU64>,
    /// Open-file-descriptor target (`None` = raise soft limit to hard limit).
    pub nofile: Option<u64>,
    /// Max in-flight requests, not TCP connections: per client connection on
    /// the gRPC port, one limit shared by all transcoded requests on the REST
    /// port (`None` = unbounded).
    pub max_connections: Option<usize>,
    /// Max decoded request size in MiB.
    pub max_request_size_mb: usize,
    /// Per-request timeout in seconds (`None` = none).
    pub request_timeout_secs: Option<u64>,
    /// How long a stopping server waits for open connections to finish
    /// before it closes them, in seconds (`None` = 15).
    pub shutdown_grace_secs: Option<std::num::NonZeroU64>,
    /// HTTP/2 keepalive ping interval in seconds (`None` = disabled).
    pub http2_keepalive_secs: Option<u64>,
    /// Block-cache size in MiB (`None` = engine default).
    pub cache_size_mb: Option<u64>,
    /// Memtable size in MiB (`None` = engine default).
    pub write_buffer_mb: Option<u64>,
    /// MVCC time-travel / `AS OF TIMESTAMP` horizon in seconds (`None` = 300).
    pub retention_window_secs: Option<u64>,
    /// Ceiling on the invariant claims held by all in-flight write attempts on
    /// this node, together (`None` = 100000).
    pub max_invariant_claims: Option<usize>,
    /// Ceiling on the commits admitted and not yet applied on this node
    /// (`None` = 10000).
    pub max_commits_in_flight: Option<usize>,
    /// How long a read waits, in ms, for commits still landing before it is
    /// answered from a view that stops behind them (`None` = 5).
    pub snapshot_wait_ms: Option<u64>,
    /// Free disk space, in bytes, below which every write is refused before
    /// it reaches the disk; reads go on (`None` = 1 GiB).
    pub min_free_bytes: Option<u64>,
    /// Applied commits each text and vector index worker holds until it has
    /// folded them (`None` = 16384); past it the worker rebuilds from the
    /// store and searches read the whole label meanwhile.
    pub index_feed_capacity: Option<usize>,
    /// Applied commits the text index worker folds in one step, and rows one
    /// step of its passes writes (`None` = 256).
    pub text_index_batch: Option<std::num::NonZeroUsize>,
    /// How often, in ms, the text index worker retries bringing a lagging
    /// text index in line and refolding failed states (`None` = 1000).
    pub text_index_retry_ms: Option<std::num::NonZeroU64>,
    /// Whether reads keep copies of temporal node states for later reads of
    /// the same state (`None` = on).
    pub temporal_node_copies: Option<bool>,
    /// Free disk space, in bytes, needed before refused writes are admitted
    /// again (`None` = 2 GiB; at least `min_free_bytes`).
    pub resume_free_bytes: Option<u64>,
    /// How often, in ms, the background monitor reads free disk space when
    /// nothing makes it read sooner (`None` = 10000).
    pub free_space_check_ms: Option<std::num::NonZeroU64>,
    /// MiB per second every compaction and the scrub read and write at most,
    /// together (`None` or 0 = unthrottled).
    pub maintenance_mb_per_sec: Option<u64>,
    /// Read latency, in ms, above which the maintenance budget backs off
    /// while it has a rate (`None` or 0 = never).
    pub maintenance_backoff_ms: Option<u64>,
    /// How the trees' compactions are chosen (`None` = leveled).
    pub compaction_strategy: Option<coordinode_storage::engine::CompactionStrategyKind>,
    /// MiB per second client writes are held to while a partition is past
    /// its slowdown threshold (`None` or 0 = full speed until the stop).
    pub write_slowdown_mb_per_sec: Option<u64>,
    /// Interleaving depth past which a compaction of the vector truth tier
    /// rewrites its blob files in key order (`None` or 0 = never).
    pub vector_locality_depth: Option<u64>,
    /// Bytes a scan reads ahead of itself in one request at most (`None` =
    /// 256 KiB, 0 = nothing ahead).
    pub scan_read_ahead_bytes: Option<u32>,
    /// Size below which separated values share a compressed block in a blob
    /// file (`None` = 8 KiB, 0 = each value on its own).
    pub blob_block_bytes: Option<u32>,
    /// Size above which a separated value is stored in chunks of this many
    /// bytes (`None` = 256 KiB).
    pub blob_chunk_bytes: Option<std::num::NonZeroU32>,
    /// Bytes of the dictionary a zstd blob file builds from its own values
    /// (`None` = 64 KiB, 0 = none).
    pub blob_file_dictionary_bytes: Option<u32>,
    /// First LSM level whose columnar pages are encoded per page (`None` = 3).
    pub columnar_encoded_from_level: Option<u8>,
    /// The shard whose node rows this engine holds (`None` = 0). The invariant
    /// guard resolves a node from its id alone and needs it to build the key.
    pub node_shard: Option<u16>,
    /// Consumer-registry heartbeat coalescing window in ms (`None` = 1000).
    pub registry_heartbeat_ms: Option<u64>,
    /// Most log entries a CDC change stream reads and sends per batch
    /// (`None` = 256).
    pub cdc_batch_size: Option<NonZeroUsize>,
    /// Most bytes of log entries the change streams' shared reader keeps in
    /// memory for streams that have not read them yet (`None` = 64 MiB).
    pub cdc_buffer_bytes: Option<usize>,
    /// Read concern of a statement that names none and whose session set
    /// none (`None` = `local`).
    pub default_read_concern: Option<ReadConcernSetting>,
    /// Read preference of a statement that names none and whose session set
    /// none (`None` = `primary`).
    pub default_read_preference: Option<ReadPreferenceSetting>,
    /// Write concern of a statement that names none and whose session set
    /// none (`None` = majority, journal, no timeout).
    pub default_write_concern: Option<WriteConcernSetting>,
    /// How long a statement that names no timeout, on a session that set
    /// none, may run from its receipt, in milliseconds; 0 sets no limit
    /// (`None` = 60000).
    pub statement_timeout_ms: Option<u64>,
    /// Interactive-transaction idle timeout in seconds.
    pub interactive_txn_idle_timeout_secs: u64,
    /// Max buffered (uncommitted) bytes per interactive transaction.
    pub interactive_txn_max_bytes: u64,
    /// What ends an interactive transaction that stays idle past the idle
    /// timeout, when its session names nothing: `rollback` or `commit`.
    pub interactive_txn_timeout_outcome: TimeoutOutcomeSetting,
    /// Runs of an auto-commit statement refused at commit for contention
    /// before the refusal is returned to the client.
    pub autocommit_retry_attempts: NonZeroU32,
    /// Wait in ms before the second run of a refused auto-commit statement,
    /// doubled for each later one.
    pub autocommit_retry_backoff_ms: u64,
    /// Client operations an issuer incarnation enrolled from now on may hold
    /// above its retired prefix before new ones are refused.
    pub operation_admission_window: std::num::NonZeroU64,
    /// Inter-node gRPC transport zstd compression level (C-zstd numbering:
    /// positive 1..=22 trade speed for ratio). Applied to inter-node wire
    /// traffic. Default 3 — zstd's standard speed/ratio default and the lowest
    /// panic-safe level (levels 1-2 use the Fast strategy whose huffman build is
    /// unguarded for sub-128 KiB messages); raise on a bandwidth-constrained link
    /// (db4 geo).
    pub wire_compression_level: i32,
    /// Path to the client TLS certificate (PEM): what clients see on the gRPC
    /// and REST ports, standalone or clustered, independent of
    /// [`Self::node_identity`]. Set together with [`Self::tls_key`] to serve
    /// clients over TLS 1.3; unset = plaintext (dev).
    pub tls_cert: Option<String>,
    /// Path to the client TLS private key (PEM), the certificate's. Required
    /// when `tls_cert` is set.
    pub tls_key: Option<String>,
    /// Path to the CA certificate (PEM) that issues client certificates,
    /// verified by the server on client connections. Needs `tls_cert`.
    pub tls_ca: Option<String>,
    /// Require + verify a client certificate (mutual TLS) on incoming client
    /// connections. Needs `tls_ca` and `tls_cert`. Default false.
    pub tls_require_client_auth: bool,
    /// Who client sessions act as; `None` when the file does not say, which
    /// is kept apart from either explicit choice.
    pub client_access: Option<ClientAccessSetting>,
    /// The API keys clients may authenticate with under
    /// `client_access: principals`.
    pub api_keys: Vec<ApiKeySetting>,
    /// The node's inter-node identity; required with `peers`. Only members
    /// are admitted under it (its certificate itself is public to anyone
    /// naming the reserved peer server name); clients are served under
    /// [`Self::tls_cert`].
    pub node_identity: Option<NodeIdentitySettings>,
    /// How long a dial to a peer may take, TCP and TLS together, in
    /// milliseconds (`None` = 5000).
    pub peer_connect_timeout_ms: Option<NonZeroU64>,
    /// How long one call to a peer may take, in milliseconds (`None` = 30000).
    /// A snapshot sent to a peer is bounded only until the peer accepts it.
    pub peer_call_timeout_ms: Option<NonZeroU64>,
    /// How long a connection accepted on the gRPC port has to complete its
    /// TLS handshake, in milliseconds (`None` = 10000).
    pub peer_handshake_timeout_ms: Option<NonZeroU64>,
    /// The longest a client or peer connection sits idle before TCP
    /// keepalive probes it, in seconds (`None` = 300). Lowers the system's
    /// setting, never raises it.
    pub tcp_keepalive_idle_secs: Option<NonZeroU64>,
    /// The longest between TCP keepalive probes once they start, in seconds
    /// (`None` = 1). Lowers the system's setting, never raises it.
    pub tcp_keepalive_interval_secs: Option<NonZeroU64>,
    /// Whether the background integrity scrub runs. Each node scrubs its own
    /// local storage independently (no leader election). Default false: a
    /// full pass reads every block, which an operator schedules deliberately.
    pub scrub_enabled: bool,
    /// Interval between background scrub cycles, in seconds. Default 7 days.
    pub scrub_interval_secs: u64,
    /// Pause between consecutive SST scans during a background scrub, in
    /// milliseconds, so the scrub yields I/O to production traffic. `None` or 0
    /// runs at full speed. Default 50.
    pub scrub_throttle_ms: Option<u64>,
    /// Whether periodic local checkpoints are taken. A checkpoint is the base for
    /// WAL-replay repair (rebuild a corrupt partition from the last checkpoint +
    /// oplog when no healthy replica can serve it). Per-node, no leader election.
    /// Default false: each checkpoint keeps every table compaction has since
    /// replaced, so the operator schedules them where that space is wanted.
    pub checkpoint_enabled: bool,
    /// Interval between periodic checkpoints, in seconds. Default 1 hour.
    pub checkpoint_interval_secs: u64,
    /// Directory checkpoints are written under. `None` derives `<data_dir>/checkpoints`.
    pub checkpoint_dir: Option<String>,
    /// Number of recent checkpoints to retain; older ones are pruned. Default 3.
    pub checkpoint_keep: usize,
    // ── Orphan blob collection ───────────────────────────────────────────────
    // Fine tunables: config-file only, no CLI flag. All take effect live
    // through `Database::set_blob_gc_policy`, applied at startup.
    /// Least time released blob content is kept before it is collected, in
    /// seconds. The MVCC retention window raises it when longer. `None` =
    /// 86400 (24 h).
    pub blob_gc_grace_secs: Option<u64>,
    /// How long an upload may stay admitted without publishing before it is
    /// fenced and its payload collected, in seconds. `None` = 3600.
    pub blob_gc_upload_expiry_secs: Option<u64>,
    /// Most items one collection pass takes from each of its queues. `None` =
    /// 1024.
    pub blob_gc_batch: Option<NonZeroUsize>,
    /// Interval between reconciliations of blob accounting against the
    /// owners, in seconds. `None` = 86400.
    pub blob_gc_reconcile_interval_secs: Option<NonZeroU64>,
    /// About how many distinct blob contents one reconciliation holds in
    /// memory at a time; a larger store is reconciled in slices. `None` =
    /// 1000000.
    pub blob_gc_reconcile_max_contents: Option<NonZeroUsize>,
    /// How soon collection retries while work is held by an upload, a reader,
    /// retained history or a failure, in seconds. `None` = 60.
    pub blob_gc_retry_interval_secs: Option<NonZeroU64>,
    /// MiB of blob payload deleted since the last compaction at which the
    /// next one runs to return their space. `0` compacts after every
    /// cleanup. `None` = 64.
    pub blob_gc_compact_after_mb: Option<u64>,
    /// Longest deleted blob payload waits for its compaction when less than
    /// `blob_gc_compact_after_mb` was deleted, in seconds. `None` = 600.
    pub blob_gc_compact_after_secs: Option<u64>,
    // ── AFTER COMMIT trigger dispatch ────────────────────────────────────────
    // Fine tunables: config-file only, no CLI flag. The first three also have a runtime seam
    // (`Database::set_trigger_dispatch_config`) the future `setParameters` admin
    // command drives; `trigger_dispatch_interval_ms` is restart-only.
    /// AFTER COMMIT trigger cascade-depth cap (the async side of L1). An
    /// async trigger chain deeper than this is dead-lettered as a cascade
    /// overflow rather than executed. Per-trigger `CASCADE_LIMIT` overrides it.
    /// `None` = 10.
    pub trigger_max_cascade_depth: Option<u32>,
    /// Default total execution attempts for an AFTER COMMIT trigger that
    /// declares no `ON ERROR` policy, before dead-lettering. Per-trigger
    /// `ON ERROR RETRY n` overrides it. `None` = 3.
    pub trigger_default_retry_attempts: Option<u32>,
    /// Default base retry backoff in ms for AFTER COMMIT triggers with no
    /// `ON ERROR` policy (per-attempt wait = `backoff * 2^attempt`). Per-trigger
    /// `WITH BACKOFF ms` overrides it. `None` = 1000.
    pub trigger_default_backoff_ms: Option<u64>,
    /// Shortest gap between two passes of the leader-gated AFTER COMMIT
    /// dispatch worker, in ms. The worker wakes on each applied entry and at
    /// the earliest scheduled retry, never on a timer of its own. Restart to
    /// change. `None` = 1000.
    pub trigger_dispatch_interval_ms: Option<u64>,
    // ── Namespace sessions ───────────────────────────────────────────────────
    // Fine tunables: config-file only, no CLI flag; live through
    // `Served::set_session_limits`, the seam the future `setParameters`
    // command drives.
    /// A namespace's session no command reached for this many seconds
    /// closes, letting go of the namespace's trees and indexes; it reopens on
    /// the next command naming the namespace. `None` = 300.
    pub namespace_idle_close_secs: Option<u64>,
    /// Namespace sessions a member keeps open at once at most: past it the
    /// one idle longest closes, and a command naming another namespace while
    /// every open session is in use is refused as busy. At least 1: a bound
    /// of none would refuse every namespace but the member's own. `None` =
    /// 1024.
    pub max_open_namespaces: Option<NonZeroUsize>,
    /// Keys belonging to whatever was registered on the [`crate::ServerBuilder`].
    ///
    /// The base server never reads this table; it exists so a registered
    /// extension can carry its own settings in the same config file without
    /// every key having to be declared here. Its contents are the extension's
    /// business, so they escape the `deny_unknown_fields` above: a typo inside
    /// this table surfaces where the extension parses it, not here.
    ///
    /// Read it through [`crate::ServerContext::extension_config`]. Each value
    /// is kept as a format-neutral tree; the extension deserializes its own
    /// type from it with `serde_json::from_value`.
    pub extensions: BTreeMap<String, serde_json::Value>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            mode: "full".to_string(),
            node_id: 1,
            grpc_addr: "[::]:7080".to_string(),
            advertise_addr: None,
            rest_addr: "[::]:7081".to_string(),
            ops_addr: "[::]:7084".to_string(),
            pg_addr: None,
            data_dir: "./data".to_string(),
            storage: StorageTopology::default(),
            peers: Vec::new(),
            membership_change_timeout_secs: None,
            join_readiness_lag_entries: None,
            join_timeout_secs: None,
            sole_voter_ready_timeout_secs: None,
            raft_snapshot_entries: None,
            raft_snapshot_log_bytes: None,
            raft_snapshot_min_interval_secs: None,
            commands_max: None,
            session_commands_max: None,
            waiting_commands_max: None,
            routed_frames_ahead: None,
            routed_row_batch_bytes: None,
            election_profile: ElectionProfile::Rack,
            election_heartbeat_ms: None,
            election_timeout_min_ms: None,
            election_timeout_max_ms: None,
            election_preference: ElectionStanding::Ordinary,
            planner_stats_ttl_secs: None,
            slow_query_ms: None,
            auto_advisory: true,
            vector_build_wait_ms: None,
            query_memory_limit_mb: None,
            vector_retired_bytes_budget: None,
            index_build_max_running: None,
            index_build_older_transactions_wait_secs: None,
            index_build_unique_read_limit: None,
            index_build_statement_wait_secs: None,
            index_check_interval_secs: None,
            index_check_repair_batch: None,
            index_check_memory_mb: None,
            index_check_max_repairs: None,
            index_implication_page: None,
            index_fold_page: None,
            index_maintenance_page_mb: None,
            nofile: None,
            max_connections: None,
            max_request_size_mb: 16,
            request_timeout_secs: None,
            shutdown_grace_secs: None,
            http2_keepalive_secs: None,
            cache_size_mb: None,
            write_buffer_mb: None,
            retention_window_secs: None,
            max_invariant_claims: None,
            max_commits_in_flight: None,
            snapshot_wait_ms: None,
            min_free_bytes: None,
            index_feed_capacity: None,
            text_index_batch: None,
            text_index_retry_ms: None,
            temporal_node_copies: None,
            resume_free_bytes: None,
            free_space_check_ms: None,
            maintenance_mb_per_sec: None,
            maintenance_backoff_ms: None,
            compaction_strategy: None,
            write_slowdown_mb_per_sec: None,
            vector_locality_depth: None,
            scan_read_ahead_bytes: None,
            blob_block_bytes: None,
            blob_chunk_bytes: None,
            blob_file_dictionary_bytes: None,
            columnar_encoded_from_level: None,
            node_shard: None,
            registry_heartbeat_ms: None,
            cdc_batch_size: None,
            cdc_buffer_bytes: None,
            default_read_concern: None,
            default_read_preference: None,
            default_write_concern: None,
            statement_timeout_ms: None,
            interactive_txn_idle_timeout_secs: 30,
            interactive_txn_max_bytes: 256 * 1024 * 1024,
            interactive_txn_timeout_outcome: TimeoutOutcomeSetting::Rollback,
            autocommit_retry_attempts: coordinode_embed::Database::DEFAULT_AUTOCOMMIT_ATTEMPTS,
            autocommit_retry_backoff_ms: 2,
            operation_admission_window:
                coordinode_embed::Database::DEFAULT_OPERATION_ADMISSION_WINDOW,
            wire_compression_level: 3,
            tls_cert: None,
            tls_key: None,
            tls_ca: None,
            tls_require_client_auth: false,
            client_access: None,
            api_keys: Vec::new(),
            node_identity: None,
            peer_connect_timeout_ms: None,
            peer_call_timeout_ms: None,
            peer_handshake_timeout_ms: None,
            tcp_keepalive_idle_secs: None,
            tcp_keepalive_interval_secs: None,
            scrub_enabled: false,
            scrub_interval_secs: 7 * 24 * 3600,
            scrub_throttle_ms: Some(50),
            checkpoint_enabled: false,
            checkpoint_interval_secs: 3600,
            checkpoint_dir: None,
            checkpoint_keep: 3,
            blob_gc_grace_secs: None,
            blob_gc_upload_expiry_secs: None,
            blob_gc_batch: None,
            blob_gc_reconcile_interval_secs: None,
            blob_gc_reconcile_max_contents: None,
            blob_gc_retry_interval_secs: None,
            blob_gc_compact_after_mb: None,
            blob_gc_compact_after_secs: None,
            trigger_max_cascade_depth: None,
            trigger_default_retry_attempts: None,
            trigger_default_backoff_ms: None,
            trigger_dispatch_interval_ms: None,
            namespace_idle_close_secs: None,
            max_open_namespaces: None,
            extensions: BTreeMap::new(),
        }
    }
}

/// Command-line overrides: every knob is optional (`None` = not given on the
/// command line, so the config-file / default value stands). The CLI parser
/// fills this; [`ServerConfig::apply_overrides`] folds it in last so the
/// command line wins over the config file.
#[derive(Debug, Default, Clone)]
pub struct CliOverrides {
    pub mode: Option<String>,
    pub node_id: Option<u64>,
    pub grpc_addr: Option<String>,
    pub advertise_addr: Option<String>,
    pub rest_addr: Option<String>,
    pub ops_addr: Option<String>,
    pub pg_addr: Option<String>,
    pub data_dir: Option<String>,
    pub peers: Option<Vec<String>>,
    pub nofile: Option<u64>,
    pub tls_cert: Option<String>,
    pub tls_key: Option<String>,
    pub tls_ca: Option<String>,
    pub tls_require_client_auth: Option<bool>,
    /// The client access chosen on the command line: required to start, as
    /// in the file, so a container or a bare binary chooses it explicitly.
    pub client_access: Option<ClientAccessSetting>,
}

impl ServerConfig {
    /// Load the config from an optional YAML file path. `None` (no `--config`)
    /// returns the built-in defaults. A given path that cannot be read or
    /// parsed is an error (fail loud rather than silently fall back).
    pub fn load(path: Option<&str>) -> Result<Self, ConfigError> {
        match path {
            None => Ok(Self::default()),
            Some(p) => {
                let text =
                    std::fs::read_to_string(p).map_err(|e| ConfigError::Read(p.to_string(), e))?;
                serde_saphyr::from_str(&text)
                    .map_err(|e| ConfigError::Parse(p.to_string(), e.to_string()))
            }
        }
    }

    /// Convert the MiB settings to bytes, refusing a value whose byte count
    /// does not fit rather than clamping it to the integer maximum.
    pub fn byte_sizes(&self) -> Result<ByteSizes, ConfigError> {
        let max_request_mib =
            u64::try_from(self.max_request_size_mb).map_err(|_| ConfigError::SizeTooLarge {
                key: "max_request_size_mb",
                mib: u64::MAX,
            })?;
        let max_request_bytes =
            usize::try_from(mib_to_bytes("max_request_size_mb", max_request_mib)?).map_err(
                |_| ConfigError::SizeTooLarge {
                    key: "max_request_size_mb",
                    mib: max_request_mib,
                },
            )?;
        Ok(ByteSizes {
            cache_bytes: self
                .cache_size_mb
                .map(|mib| mib_to_bytes("cache_size_mb", mib))
                .transpose()?,
            write_buffer_bytes: self
                .write_buffer_mb
                .map(|mib| mib_to_bytes("write_buffer_mb", mib))
                .transpose()?,
            max_request_bytes,
            maintenance_bytes_per_sec: self
                .maintenance_mb_per_sec
                .map(|mib| mib_to_bytes("maintenance_mb_per_sec", mib))
                .transpose()?,
            write_slowdown_bytes_per_sec: self
                .write_slowdown_mb_per_sec
                .map(|mib| mib_to_bytes("write_slowdown_mb_per_sec", mib))
                .transpose()?,
        })
    }

    /// The consistency settings a statement falls back to, with the built-in
    /// value for every key the file left out.
    pub fn statement_defaults(&self) -> StatementDefaults {
        let builtin = StatementDefaults::default();
        StatementDefaults {
            read_concern: self
                .default_read_concern
                .map_or(builtin.read_concern, Into::into),
            read_preference: self
                .default_read_preference
                .map_or(builtin.read_preference, Into::into),
            write_concern: self
                .default_write_concern
                .map_or(builtin.write_concern, |s| s.0),
            statement_timeout: self
                .statement_timeout_ms
                .map_or(builtin.statement_timeout, StatementTimeout::from_millis),
        }
    }

    /// Fold command-line overrides in last: any field the CLI set (`Some`)
    /// wins over the config-file / default value; fields the CLI left `None`
    /// keep the resolved value.
    pub fn apply_overrides(&mut self, o: &CliOverrides) {
        if let Some(v) = &o.mode {
            self.mode = v.clone();
        }
        if let Some(v) = o.node_id {
            self.node_id = v;
        }
        if let Some(v) = &o.grpc_addr {
            self.grpc_addr = v.clone();
        }
        if o.advertise_addr.is_some() {
            self.advertise_addr = o.advertise_addr.clone();
        }
        if let Some(v) = &o.rest_addr {
            self.rest_addr = v.clone();
        }
        if let Some(v) = &o.ops_addr {
            self.ops_addr = v.clone();
        }
        if o.pg_addr.is_some() {
            self.pg_addr = o.pg_addr.clone();
        }
        if let Some(v) = &o.data_dir {
            self.data_dir = v.clone();
            // The command line wins over the file: an explicit `--data` names
            // a single directory, which cannot express a multi-endpoint
            // topology, so it overrides any `storage.endpoints` the file set
            // and collapses to the single-endpoint desugar at this path.
            self.storage.endpoints.clear();
        }
        if let Some(v) = &o.peers {
            self.peers = v.clone();
        }
        if o.nofile.is_some() {
            self.nofile = o.nofile;
        }
        if o.tls_cert.is_some() {
            self.tls_cert = o.tls_cert.clone();
        }
        if o.tls_key.is_some() {
            self.tls_key = o.tls_key.clone();
        }
        if o.tls_ca.is_some() {
            self.tls_ca = o.tls_ca.clone();
        }
        if let Some(v) = o.tls_require_client_auth {
            self.tls_require_client_auth = v;
        }
        if o.client_access.is_some() {
            self.client_access = o.client_access;
        }
    }

    /// The directory periodic checkpoints are written under: the configured
    /// `checkpoint_dir`, or `<data_dir>/checkpoints` when unset.
    #[must_use]
    pub fn checkpoint_directory(&self) -> std::path::PathBuf {
        match &self.checkpoint_dir {
            Some(d) => std::path::PathBuf::from(d),
            None => std::path::Path::new(&self.data_dir).join("checkpoints"),
        }
    }

    /// Build the background-scrub config from the resolved server settings.
    /// A `scrub_throttle_ms` of 0 maps to "no throttle" (full speed).
    #[must_use]
    pub fn scrub_config(&self) -> coordinode_storage::scrub::ScrubConfig {
        coordinode_storage::scrub::ScrubConfig {
            enabled: self.scrub_enabled,
            interval: std::time::Duration::from_secs(self.scrub_interval_secs),
            throttle: self
                .scrub_throttle_ms
                .filter(|&ms| ms > 0)
                .map(std::time::Duration::from_millis),
            parallelism: 1,
        }
    }

    /// Build the runtime-tunable AFTER COMMIT trigger dispatch config
    /// from the resolved file settings, applying the built-in defaults for unset
    /// knobs. Applied to the `Database` at startup via
    /// `set_trigger_dispatch_config`; the same setter is the future
    /// `setParameters` seam.
    #[must_use]
    pub fn trigger_dispatch_config(&self) -> coordinode_embed::TriggerDispatchConfig {
        let d = coordinode_embed::TriggerDispatchConfig::default();
        coordinode_embed::TriggerDispatchConfig {
            max_cascade_depth: self
                .trigger_max_cascade_depth
                .unwrap_or(d.max_cascade_depth),
            default_retry_attempts: self
                .trigger_default_retry_attempts
                .unwrap_or(d.default_retry_attempts),
            default_backoff_ms: self
                .trigger_default_backoff_ms
                .unwrap_or(d.default_backoff_ms),
        }
    }

    /// The orphan blob collector's policy: each value the file sets, the
    /// built-in default for the rest. Applied to the `Database` at startup
    /// through `set_blob_gc_policy`, which also retunes it live.
    #[must_use]
    pub fn blob_gc_policy(&self) -> coordinode_embed::db::GcPolicy {
        use std::time::Duration;
        let d = coordinode_embed::db::GcPolicy::default();
        coordinode_embed::db::GcPolicy {
            grace: self.blob_gc_grace_secs.map_or(d.grace, Duration::from_secs),
            upload_expiry: self
                .blob_gc_upload_expiry_secs
                .map_or(d.upload_expiry, Duration::from_secs),
            batch: self.blob_gc_batch.map_or(d.batch, NonZeroUsize::get),
            reconcile_every: self
                .blob_gc_reconcile_interval_secs
                .map_or(d.reconcile_every, |s| Duration::from_secs(s.get())),
            reconcile_max_contents: self
                .blob_gc_reconcile_max_contents
                .map_or(d.reconcile_max_contents, NonZeroUsize::get),
            retry_interval: self
                .blob_gc_retry_interval_secs
                .map_or(d.retry_interval, |s| Duration::from_secs(s.get())),
            // More MiB than bytes can count is a threshold never reached,
            // which is what so large a setting asks for.
            compact_after_bytes: self
                .blob_gc_compact_after_mb
                .map_or(d.compact_after_bytes, |mb| mb.saturating_mul(1 << 20)),
            compact_after: self
                .blob_gc_compact_after_secs
                .map_or(d.compact_after, Duration::from_secs),
        }
    }

    /// Shortest gap between AFTER COMMIT dispatch passes (default 1s).
    #[must_use]
    pub fn trigger_dispatch_interval(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.trigger_dispatch_interval_ms.unwrap_or(1000))
    }

    /// The bounds on a member's namespace sessions: the file's values, each
    /// unset one at its default.
    #[must_use]
    pub fn namespace_session_limits(&self) -> coordinode_embed::replication::SessionLimits {
        let d = coordinode_embed::replication::SessionLimits::default();
        coordinode_embed::replication::SessionLimits {
            idle_close: self
                .namespace_idle_close_secs
                .map_or(d.idle_close, std::time::Duration::from_secs),
            max_open: self
                .max_open_namespaces
                .map_or(d.max_open, NonZeroUsize::get),
        }
    }

    /// The election timing the group runs: the profile, with each value the
    /// file sets in its place.
    ///
    /// # Errors
    ///
    /// The timing would let a healthy group keep electing, or its election
    /// window is empty.
    pub fn election_timing(&self) -> Result<coordinode_raft::cluster::ElectionTiming, String> {
        use coordinode_raft::cluster::ElectionTiming;
        let base = match self.election_profile {
            ElectionProfile::Rack => ElectionTiming::RACK,
            ElectionProfile::PersonalFleet => ElectionTiming::PERSONAL_FLEET,
        };
        let ms = |v: Option<NonZeroU64>, default| {
            v.map_or(default, |v| std::time::Duration::from_millis(v.get()))
        };
        ElectionTiming::new(
            ms(self.election_heartbeat_ms, base.heartbeat()),
            ms(self.election_timeout_min_ms, base.election_min()),
            ms(self.election_timeout_max_ms, base.election_max()),
        )
        .map_err(|e| format!("election timing: {e}"))
    }

    /// When this member stands for election.
    #[must_use]
    pub fn election_preference(&self) -> coordinode_raft::cluster::ElectionPreference {
        match self.election_preference {
            ElectionStanding::Ordinary => coordinode_raft::cluster::ElectionPreference::Ordinary,
            ElectionStanding::Last => coordinode_raft::cluster::ElectionPreference::Last,
        }
    }

    /// The bounds of the inter-node channel, the built-in ones where unset.
    #[must_use]
    pub fn peer_timeouts(&self) -> coordinode_wire::peer::PeerTimeouts {
        let d = coordinode_wire::peer::PeerTimeouts::default();
        let ms = |v: Option<NonZeroU64>, default| {
            v.map_or(default, |v| std::time::Duration::from_millis(v.get()))
        };
        let secs = |v: Option<NonZeroU64>, default| {
            v.map_or(default, |v| std::time::Duration::from_secs(v.get()))
        };
        coordinode_wire::peer::PeerTimeouts {
            connect: ms(self.peer_connect_timeout_ms, d.connect),
            call: ms(self.peer_call_timeout_ms, d.call),
            handshake: ms(self.peer_handshake_timeout_ms, d.handshake),
            keepalive: coordinode_wire::peer::Keepalive {
                idle: secs(self.tcp_keepalive_idle_secs, d.keepalive.idle),
                interval: secs(self.tcp_keepalive_interval_secs, d.keepalive.interval),
            },
        }
    }

    /// Resolve the storage endpoints for this node.
    ///
    /// With an explicit `storage.endpoints` list, that list is the topology
    /// verbatim. With no endpoints configured (the common single-disk case),
    /// desugar `data_dir` into one durable HDD warm-tier endpoint named
    /// `default` — the historical single-endpoint behaviour.
    #[must_use]
    pub fn storage_endpoints(&self) -> Vec<EndpointConfig> {
        if self.storage.endpoints.is_empty() {
            vec![EndpointConfig::new(
                "default",
                &self.data_dir,
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]
        } else {
            self.storage.endpoints.clone()
        }
    }

    /// Build the [`StorageConfig`] for this node from the resolved endpoint
    /// topology ([`Self::storage_endpoints`]). This is the single place the
    /// server turns operator config into a storage-engine config; every
    /// subcommand that opens the engine routes through it.
    ///
    /// # Errors
    /// When the endpoint topology cannot host the engine (see
    /// [`StorageConfig::try_with_endpoints`]).
    pub fn resolve_storage_config(&self) -> Result<StorageConfig, EndpointConfigError> {
        let mut cfg = StorageConfig::try_with_endpoints(self.storage_endpoints())?;
        cfg.backpressure = self.storage.backpressure;
        let compression = &self.storage.compression;
        set_if_given(&mut cfg.compression.hot_codec, compression.hot);
        set_if_given(&mut cfg.compression.cold_codec, compression.cold);
        set_if_given(
            &mut cfg.compression.cold_level_threshold,
            compression.cold_level_threshold,
        );
        if !compression.partitions.is_empty() {
            cfg.partition_compression = Some(compression.partitions.clone());
        }
        let oplog = self.storage.oplog;
        set_if_given(
            &mut cfg.oplog_segment_max_bytes,
            oplog.segment_max_bytes.map(NonZeroU64::get),
        );
        set_if_given(
            &mut cfg.oplog_segment_max_entries,
            oplog.segment_max_entries.map(NonZeroU32::get),
        );
        set_if_given(&mut cfg.oplog_retention_secs, oplog.retention_secs);
        set_if_given(&mut cfg.oplog_sync_method, oplog.sync_method);
        set_if_given(
            &mut cfg.volatile_flush_interval_ms,
            oplog.volatile_flush_interval_ms,
        );
        set_if_given(&mut cfg.volatile_flush_bytes, oplog.volatile_flush_bytes);
        set_if_given(
            &mut cfg.local_journal_compact_entries,
            oplog.local_journal_compact_entries.map(NonZeroU64::get),
        );
        // The MVCC time-travel window is an engine setting: the engine holds
        // its GC watermark back by it on every node, registry or not.
        set_if_given(&mut cfg.retention_window_secs, self.retention_window_secs);
        // The invariant guard lives in the engine, so both of its settings are
        // engine settings: what it may hold, and where it looks for a node.
        set_if_given(&mut cfg.max_invariant_claims, self.max_invariant_claims);
        set_if_given(&mut cfg.max_commits_in_flight, self.max_commits_in_flight);
        set_if_given(&mut cfg.index_feed_capacity, self.index_feed_capacity);
        set_if_given(
            &mut cfg.text_index_batch,
            self.text_index_batch.map(NonZeroUsize::get),
        );
        set_if_given(
            &mut cfg.text_index_retry_ms,
            self.text_index_retry_ms.map(NonZeroU64::get),
        );
        set_if_given(&mut cfg.temporal_node_copies, self.temporal_node_copies);
        set_if_given(&mut cfg.min_free_bytes, self.min_free_bytes);
        set_if_given(&mut cfg.resume_free_bytes, self.resume_free_bytes);
        set_if_given(
            &mut cfg.free_space_check_ms,
            self.free_space_check_ms.map(NonZeroU64::get),
        );
        // The maintenance rate is converted to bytes with the other MiB
        // settings (`byte_sizes`); its backoff needs no conversion.
        set_if_given(&mut cfg.maintenance_backoff_ms, self.maintenance_backoff_ms);
        set_if_given(&mut cfg.compaction_strategy, self.compaction_strategy);
        set_if_given(&mut cfg.vector_locality_depth, self.vector_locality_depth);
        set_if_given(&mut cfg.scan_read_ahead_bytes, self.scan_read_ahead_bytes);
        set_if_given(&mut cfg.blob_block_bytes, self.blob_block_bytes);
        set_if_given(&mut cfg.blob_chunk_bytes, self.blob_chunk_bytes);
        set_if_given(
            &mut cfg.blob_file_dictionary_bytes,
            self.blob_file_dictionary_bytes,
        );
        set_if_given(
            &mut cfg.columnar_encoded_from_level,
            self.columnar_encoded_from_level,
        );
        set_if_given(&mut cfg.snapshot_wait_ms, self.snapshot_wait_ms);
        set_if_given(&mut cfg.node_shard, self.node_shard);
        Ok(cfg)
    }

    /// Whether any configured endpoint's effective ECC policy is "on".
    ///
    /// Used at startup to warn when an operator requested per-block ECC
    /// (`page_ecc: force_on`, or a `degraded` endpoint under the `auto` rule)
    /// but the binary was built without the `page_ecc` feature, so the request
    /// has no on-disk effect.
    #[must_use]
    pub fn page_ecc_requested(&self) -> bool {
        self.storage_endpoints()
            .iter()
            .any(EndpointConfig::is_page_ecc_enabled)
    }
}

/// An engine setting the operator overrode takes the configured value; one
/// left out of the configuration keeps the engine's default.
fn set_if_given<T>(setting: &mut T, configured: Option<T>) {
    if let Some(value) = configured {
        *setting = value;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
