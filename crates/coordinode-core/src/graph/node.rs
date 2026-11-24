//! Node storage: key encoding, ID allocation, and record serialization.
//!
//! Nodes are stored as single KV entries in the `node:` partition:
//!
//! ```text
//! Key:   node:<shard_id u16 BE>:<node_id u64 BE>
//! Value: MessagePack [labels, props: map<u32, Value>, extra?: map<String, Value>]
//! ```
//!
//! Both maps are written with keys ascending, so equal records have equal bytes.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::schema::label_id::LabelId;

/// Width of the `origin_shard_hint` field in the NodeId u64.
///
/// Layout: `[20 bits origin_shard_hint][44 bits sequence]`. The hint records
/// the shard where the node was originally created — it is immutable and
/// never rewritten, even across re-shards. CE single-shard deployments use
/// hint = 0 (reserved sentinel meaning "consult the routing layer").
pub const NODE_ID_HINT_BITS: u32 = 20;

/// Width of the `sequence` field in the NodeId u64.
pub const NODE_ID_SEQUENCE_BITS: u32 = 64 - NODE_ID_HINT_BITS;

/// Inclusive maximum value for the `sequence` field — wrap into hint bits is
/// a hard panic in the allocator (would corrupt routing).
pub const NODE_ID_MAX_SEQUENCE: u64 = (1u64 << NODE_ID_SEQUENCE_BITS) - 1;

/// Inclusive maximum value for the `shard_hint` field.
pub const NODE_ID_MAX_HINT: u32 = (1u32 << NODE_ID_HINT_BITS) - 1;

/// Length of the token that identifies one NodeId lease grant.
pub const NODE_LEASE_TOKEN_LEN: usize = 16;

/// Schema key prefix of the granted NodeId leases. One write-once record per
/// grant, keyed by its ceiling (big-endian, so the last record holds the
/// ceiling every new grant starts from) and holding the grant's token.
pub const NODE_LEASE_KEY_PREFIX: &[u8] = b"ids:node_lease:";

/// Schema key of the lease record whose ceiling is `ceiling`.
pub fn node_lease_key(ceiling: u64) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_LEASE_KEY_PREFIX.len() + 8);
    key.extend_from_slice(NODE_LEASE_KEY_PREFIX);
    key.extend_from_slice(&ceiling.to_be_bytes());
    key
}

/// The ceiling a lease record key names, or `None` for any other key.
pub fn decode_node_lease_key(key: &[u8]) -> Option<u64> {
    let raw: [u8; 8] = key.strip_prefix(NODE_LEASE_KEY_PREFIX)?.try_into().ok()?;
    Some(u64::from_be_bytes(raw))
}

/// A unique 64-bit node identifier with embedded origin-shard hint.
///
/// Layout: `[20 bits origin_shard_hint][44 bits sequence]`. The hint records
/// the shard where the node was originally created (immutable for the
/// lifetime of the node); the sequence is per-shard monotonic. CE uses
/// hint = 0; EE uses coordinator-assigned hints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(u64);

impl NodeId {
    /// Create a NodeId from a raw u64.
    pub fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Compose a NodeId from `(shard_hint, sequence)`.
    ///
    /// Panics if `shard_hint > NODE_ID_MAX_HINT` or `sequence > NODE_ID_MAX_SEQUENCE`
    /// — both are architectural invariants and a violation indicates a bug in
    /// the caller (coordinator misconfiguration or allocator wrap).
    pub fn compose(shard_hint: u32, sequence: u64) -> Self {
        assert!(
            shard_hint <= NODE_ID_MAX_HINT,
            "shard_hint {shard_hint} exceeds 20-bit ceiling {NODE_ID_MAX_HINT}"
        );
        assert!(
            sequence <= NODE_ID_MAX_SEQUENCE,
            "sequence {sequence} exceeds 44-bit ceiling {NODE_ID_MAX_SEQUENCE}"
        );
        Self((u64::from(shard_hint) << NODE_ID_SEQUENCE_BITS) | sequence)
    }

    /// Get the raw u64 value.
    pub fn as_raw(self) -> u64 {
        self.0
    }

    /// Extract the origin shard hint (top 20 bits).
    ///
    /// In CE this is always 0. In EE it identifies the shard on which the
    /// node was originally created. Re-sharding does not rewrite this value.
    pub fn origin_shard_hint(self) -> u32 {
        (self.0 >> NODE_ID_SEQUENCE_BITS) as u32
    }

    /// Extract the per-shard sequence (bottom 44 bits).
    pub fn sequence(self) -> u64 {
        self.0 & NODE_ID_MAX_SEQUENCE
    }
}

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "node:{}", self.0)
    }
}

/// Crockford base32 alphabet — 32 characters, no `I`, `L`, `O`, `U`
/// (visually ambiguous or potentially obscene). Chosen for external
/// identifiers because case-insensitive, URL-safe, and copy-paste robust.
const CROCKFORD_BASE32: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

impl NodeId {
    /// Encode the NodeId as a Crockford base32 string for external (`elementId`)
    /// use. 13 ASCII characters, bijective with the underlying u64.
    ///
    /// Encoding splits the 64-bit value into 13 × 5-bit groups (the top group
    /// uses 4 bits; the high bit is always zero by construction since u64 has
    /// 64 bits = 12 × 5 + 4). The result is time-sortable within a shard
    /// (sequence grows monotonically) and stable across re-shards (since NodeId
    /// is immutable). No mapping table is required — the inverse is computed
    /// directly from the characters.
    pub fn to_element_id(self) -> String {
        let raw = self.0;
        // 64 bits → 13 characters, MSB first. Use 4 bits for the top character
        // (highest nibble) and 5 bits for the remaining 12. Every byte we
        // write is a Crockford base32 digit (ASCII subset of UTF-8), so
        // `from_utf8` is guaranteed to succeed and `expect` documents the
        // invariant for readers.
        let mut out = String::with_capacity(13);
        out.push(CROCKFORD_BASE32[((raw >> 60) & 0xF) as usize] as char);
        for i in 0..12 {
            let shift = 55 - (i as u32) * 5;
            let idx = ((raw >> shift) & 0x1F) as usize;
            out.push(CROCKFORD_BASE32[idx] as char);
        }
        out
    }

    /// Decode a Crockford base32 `elementId` back into a NodeId.
    ///
    /// Returns `None` if the input is not exactly 13 valid Crockford base32
    /// characters. Case-insensitive — `I`, `L` are normalised to `1`, `O` to
    /// `0` (Crockford's tolerance rules), other invalid characters fail.
    pub fn from_element_id(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 13 {
            return None;
        }
        // First character carries 4 bits (top nibble of the u64).
        let v0 = decode_crockford_char(bytes[0])?;
        if v0 > 0xF {
            return None;
        }
        let mut raw: u64 = u64::from(v0) << 60;
        for i in 0..12 {
            let v = decode_crockford_char(bytes[i + 1])?;
            let shift = 55 - (i as u32) * 5;
            raw |= u64::from(v) << shift;
        }
        Some(Self(raw))
    }
}

/// Decode a single Crockford base32 character to its 5-bit value.
///
/// Accepts case-insensitive `0-9`, `A-H`, `J`, `K`, `M`, `N`, `P-T`, `V-Z`
/// plus Crockford normalisations: `I`/`L` → `1`, `O` → `0`.
fn decode_crockford_char(c: u8) -> Option<u8> {
    match c {
        b'0' | b'O' | b'o' => Some(0),
        b'1' | b'I' | b'i' | b'L' | b'l' => Some(1),
        b'2'..=b'9' => Some(c - b'0'),
        b'A'..=b'H' => Some(c - b'A' + 10),
        b'a'..=b'h' => Some(c - b'a' + 10),
        b'J' | b'j' => Some(18),
        b'K' | b'k' => Some(19),
        b'M' | b'm' => Some(20),
        b'N' | b'n' => Some(21),
        b'P'..=b'T' => Some(c - b'P' + 22),
        b'p'..=b't' => Some(c - b'p' + 22),
        b'V'..=b'Z' => Some(c - b'V' + 27),
        b'v'..=b'z' => Some(c - b'v' + 27),
        _ => None,
    }
}

/// A range of sequences `(base, ceiling]` granted to one allocator by the
/// replicated log: no other allocator is ever granted any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdLease {
    /// The last sequence below the range.
    pub base: u64,
    /// The last sequence in the range.
    pub ceiling: u64,
}

/// Why an allocator could not hand out an identifier.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdLeaseError {
    /// The shard's sequence space is used up.
    #[error("the NodeId sequence space of shard {shard_hint} is exhausted")]
    Exhausted {
        /// The shard whose space ran out.
        shard_hint: u32,
    },
    /// This member does not lead, so the log takes no grant from it; the
    /// leader is named when one is known. Nothing was granted.
    #[error("no NodeId lease was granted: not the leader{}", match leader_id {
        Some(id) => format!("; leader is node {id}"),
        None => String::from("; no leader known yet"),
    })]
    NotLeader {
        /// The member the group last named leader; `None` during an election.
        leader_id: Option<u64>,
    },
    /// The lease record did not fit the endpoint's hard limit: the statement
    /// that needed it is refused as any write past the limit is. Nothing was
    /// granted.
    #[error(
        "no NodeId lease was granted: endpoint {endpoint_id:?} capacity exhausted \
         (used={used_bytes}, hard_limit={hard_limit_bytes})"
    )]
    CapacityExhausted {
        /// The endpoint whose limit refused the record.
        endpoint_id: String,
        /// What the endpoint held or had promised.
        used_bytes: u64,
        /// Its hard limit.
        hard_limit_bytes: u64,
    },
    /// The log did not grant a lease for another reason.
    #[error("no NodeId lease was granted: {0}")]
    NotGranted(String),
    /// The statement the lease was taken for reached its deadline or was
    /// cancelled while the grant waited; no lease was installed for it.
    #[error("no NodeId lease was granted: {0}")]
    Stopped(crate::budget::BudgetStop),
    /// The reserver answered with a range the allocator cannot use.
    #[error("the NodeId lease ({base}, {ceiling}] is not a valid range")]
    InvalidLease {
        /// The lease's base.
        base: u64,
        /// The lease's ceiling.
        ceiling: u64,
    },
}

/// Takes NodeId leases from the replicated log for a [`NodeIdAllocator`].
///
/// Each successful call returns a range no other call, on any member, ever
/// returns, and above every range granted before it; it is durable before
/// it returns, so no crash lets it be granted again.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot grant NodeId leases",
    label = "not an `IdLeaseReserver`",
    note = "the embedded database grants leases through its proposal pipeline"
)]
pub trait IdLeaseReserver: Send + Sync {
    /// Take a new lease, on behalf of the statement whose budget is `stop`
    /// when one asks for it: its deadline or cancellation ends any wait for
    /// the grant.
    ///
    /// # Errors
    ///
    /// The log refused or could not complete the grant, or
    /// [`IdLeaseError::Stopped`].
    fn reserve(&self, stop: Option<&crate::budget::QueryBudget>) -> Result<IdLease, IdLeaseError>;
}

/// Bits of the counter and ceiling words that carry the lease epoch, above
/// the sequence.
const LEASE_EPOCH_SHIFT: u32 = NODE_ID_SEQUENCE_BITS;

/// Lease epochs wrap within 20 bits. Leases take even epochs only (each new
/// one is two past the last), so a draw that carries past the top of the
/// sequence space lands on an odd epoch no lease is ever read against.
const LEASE_EPOCH_MASK: u64 = (1 << (64 - LEASE_EPOCH_SHIFT)) - 1;

/// Per-shard NodeId allocator that hands out sequences only from a lease.
///
/// Lock-free. `counter` and `ceiling` each carry `[lease epoch: 20][44 bits]`:
/// the last sequence drawn and the lease's last sequence. A draw is one
/// `fetch_add` and one load, and counts only when its epoch is the ceiling's
/// and it does not pass the ceiling. A new lease publishes its ceiling, with
/// the next epoch, before its counter, so a sequence drawn under an old lease
/// is never read against a new one: a range granted to someone else is never
/// taken for ours. Sequences skipped on a lease change are gaps, never
/// duplicates.
///
/// Sequence is constrained to `[1, NODE_ID_MAX_SEQUENCE]`: a wrap would leak
/// sequence bits into the hint and map nodes to phantom shards.
pub struct NodeIdAllocator {
    shard_hint: u32,
    counter: AtomicU64,
    ceiling: AtomicU64,
    reserver: Option<Arc<dyn IdLeaseReserver>>,
}

impl NodeIdAllocator {
    /// An allocator that owns the whole sequence space of `shard_hint`,
    /// starting at 1: for a store no other member writes to (tests, tools).
    ///
    /// # Panics
    ///
    /// `shard_hint` exceeds `NODE_ID_MAX_HINT`.
    pub fn new(shard_hint: u32) -> Self {
        Self::unleased(NodeId::compose(Self::checked_hint(shard_hint), 0))
    }

    /// An allocator that owns the sequence space above `last_id`, with its
    /// shard hint, and hands out `last_id + 1` first.
    pub fn resume_from(last_id: NodeId) -> Self {
        Self::unleased(last_id)
    }

    /// An allocator that takes its sequences from leases `reserver` grants.
    /// It holds none until the first draw asks for one.
    ///
    /// # Panics
    ///
    /// `shard_hint` exceeds `NODE_ID_MAX_HINT`.
    pub fn leased(shard_hint: u32, reserver: Arc<dyn IdLeaseReserver>) -> Self {
        Self {
            shard_hint: Self::checked_hint(shard_hint),
            counter: AtomicU64::new(0),
            ceiling: AtomicU64::new(0),
            reserver: Some(reserver),
        }
    }

    fn unleased(last_id: NodeId) -> Self {
        Self {
            shard_hint: last_id.origin_shard_hint(),
            counter: AtomicU64::new(last_id.sequence()),
            ceiling: AtomicU64::new(NODE_ID_MAX_SEQUENCE),
            reserver: None,
        }
    }

    fn checked_hint(shard_hint: u32) -> u32 {
        assert!(
            shard_hint <= NODE_ID_MAX_HINT,
            "shard_hint {shard_hint} exceeds 20-bit ceiling {NODE_ID_MAX_HINT}"
        );
        shard_hint
    }

    /// Allocate the next node ID for this shard, taking a new lease when the
    /// current one is used up, on behalf of the statement whose budget is
    /// `stop` when one draws it.
    ///
    /// # Errors
    ///
    /// The sequence space is exhausted, or a lease was needed and not
    /// granted (with [`IdLeaseError::Stopped`] when the statement stopped
    /// while the grant waited).
    pub fn next(&self, stop: Option<&crate::budget::QueryBudget>) -> Result<NodeId, IdLeaseError> {
        loop {
            let drawn = self.counter.fetch_add(1, Ordering::AcqRel) + 1;
            let ceiling = self.ceiling.load(Ordering::Acquire);
            let (drawn_epoch, lease_epoch) =
                (drawn >> LEASE_EPOCH_SHIFT, ceiling >> LEASE_EPOCH_SHIFT);
            if drawn_epoch == lease_epoch {
                if drawn & NODE_ID_MAX_SEQUENCE <= ceiling & NODE_ID_MAX_SEQUENCE {
                    return Ok(NodeId::compose(
                        self.shard_hint,
                        drawn & NODE_ID_MAX_SEQUENCE,
                    ));
                }
                self.renew(ceiling, stop)?;
            } else if drawn_epoch == (lease_epoch + 1) & LEASE_EPOCH_MASK {
                // The draw carried past the top of the sequence space into
                // the odd epoch no lease ever uses.
                self.renew(ceiling, stop)?;
            }
            // Otherwise the lease changed after the draw: draw again.
        }
    }

    /// Replace the lease whose ceiling word is `exhausted`. Several threads
    /// may exhaust it at once; the first to install a new lease wins and the
    /// leases the others took are left unused.
    fn renew(
        &self,
        exhausted: u64,
        stop: Option<&crate::budget::QueryBudget>,
    ) -> Result<(), IdLeaseError> {
        let Some(reserver) = &self.reserver else {
            return Err(IdLeaseError::Exhausted {
                shard_hint: self.shard_hint,
            });
        };
        let lease = reserver.reserve(stop)?;
        if lease.base >= lease.ceiling || lease.ceiling > NODE_ID_MAX_SEQUENCE {
            return Err(IdLeaseError::InvalidLease {
                base: lease.base,
                ceiling: lease.ceiling,
            });
        }
        let epoch = ((exhausted >> LEASE_EPOCH_SHIFT) + 2) & LEASE_EPOCH_MASK;
        let tagged = |sequence: u64| (epoch << LEASE_EPOCH_SHIFT) | sequence;
        if self
            .ceiling
            .compare_exchange(
                exhausted,
                tagged(lease.ceiling),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            self.counter.store(tagged(lease.base), Ordering::Release);
        }
        Ok(())
    }

    /// The shard hint this allocator is configured for.
    pub fn shard_hint(&self) -> u32 {
        self.shard_hint
    }
}

// -- Key encoding --

/// Key prefix for node records. Public so that a scan of every node row
/// names the prefix from here rather than repeating the literal.
pub const NODE_KEY_PREFIX: &[u8] = b"node:";

/// Encode a node key: `node:<shard_id u16 BE>:<node_id u64 BE>`.
///
/// Big-endian ensures lexicographic ordering matches numeric ordering,
/// enabling efficient range scans within a shard.
pub fn encode_node_key(shard_id: u16, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_KEY_LEN);
    push_node_key(&mut key, shard_id, node_id);
    key
}

/// Bytes of every key [`encode_node_key`] makes.
pub const NODE_KEY_LEN: usize = NODE_KEY_PREFIX.len() + 2 + 1 + 8;

/// Append the key [`encode_node_key`] makes to `out`: many keys laid end to
/// end in one buffer, [`NODE_KEY_LEN`] bytes each.
pub fn push_node_key(out: &mut Vec<u8>, shard_id: u16, node_id: NodeId) {
    out.extend_from_slice(NODE_KEY_PREFIX);
    out.extend_from_slice(&shard_id.to_be_bytes());
    out.push(b':');
    out.extend_from_slice(&node_id.as_raw().to_be_bytes());
}

/// Decode a node key back into (shard_id, node_id).
///
/// Returns `None` if the key doesn't match the expected non-temporal format.
/// For temporal node keys (with the 9-byte valid_from suffix), use
/// [`decode_temporal_node_key`].
pub fn decode_node_key(key: &[u8]) -> Option<(u16, NodeId)> {
    let prefix_len = NODE_KEY_PREFIX.len();
    // node: (5) + shard (2) + : (1) + id (8) = 16
    if key.len() != prefix_len + 2 + 1 + 8 {
        return None;
    }
    if &key[..prefix_len] != NODE_KEY_PREFIX {
        return None;
    }
    if key[prefix_len + 2] != b':' {
        return None;
    }
    let shard_id = u16::from_be_bytes(key[prefix_len..prefix_len + 2].try_into().ok()?);
    let node_id = u64::from_be_bytes(key[prefix_len + 3..prefix_len + 11].try_into().ok()?);
    Some((shard_id, NodeId(node_id)))
}

/// Encode a temporal node key:
/// `node:<shard_id u16 BE>:<node_id u64 BE>:<valid_from sortable u64 BE>`.
///
/// One entry per version. Multiple versions of the same `node_id` coexist
/// on a temporal label; an "active at valid-time T" query prefix-scans
/// [`temporal_node_id_prefix`] and stops at the upper bound. Symmetric with
/// the temporal-edge layout.
///
/// 17-byte suffix total: `node:` (5) + shard (2) + `:` (1) + id (8) + `:` (1) + valid_from (8).
pub fn encode_temporal_node_key(shard_id: u16, node_id: NodeId, valid_from_ms: i64) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_KEY_PREFIX.len() + 2 + 1 + 8 + 1 + 8);
    key.extend_from_slice(NODE_KEY_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&crate::graph::edge::encode_valid_from_sortable(
        valid_from_ms,
    ));
    key
}

/// Decode a temporal node key into `(shard_id, node_id, valid_from)`.
///
/// Returns `None` if the key isn't well-formed. The temporal form is
/// 25 bytes total (8 more than the non-temporal 16-byte form).
pub fn decode_temporal_node_key(key: &[u8]) -> Option<(u16, NodeId, i64)> {
    let prefix_len = NODE_KEY_PREFIX.len();
    // node: (5) + shard (2) + : (1) + id (8) + : (1) + valid_from (8) = 25
    if key.len() != prefix_len + 2 + 1 + 8 + 1 + 8 {
        return None;
    }
    if &key[..prefix_len] != NODE_KEY_PREFIX {
        return None;
    }
    if key[prefix_len + 2] != b':' || key[prefix_len + 11] != b':' {
        return None;
    }
    let shard_id = u16::from_be_bytes(key[prefix_len..prefix_len + 2].try_into().ok()?);
    let node_id = u64::from_be_bytes(key[prefix_len + 3..prefix_len + 11].try_into().ok()?);
    let vf_bytes: [u8; 8] = key[prefix_len + 12..prefix_len + 20].try_into().ok()?;
    let valid_from = crate::graph::edge::decode_valid_from_sortable(vf_bytes);
    Some((shard_id, NodeId(node_id), valid_from))
}

/// Prefix of every assertion of the canonical history of temporal nodes.
pub const NODE_HISTORY_PREFIX: &[u8] = b"nhist:";

/// Bytes of an assertion's key: the prefix, shard (2), `:` (1), node (8),
/// `:` (1), valid_from (8), `:` (1) and the asserting commit (8).
const NODE_HISTORY_KEY_LEN: usize = NODE_HISTORY_PREFIX.len() + 2 + 1 + 8 + 1 + 8 + 1 + 8;

/// The key of the assertions of one version of a temporal node, all but the
/// asserting commit, which the commit appends:
/// `nhist:<shard_id u16 BE>:<node_id u64 BE>:<valid_from sortable>:`.
/// One assertion per commit stating the version: a correction with the same
/// valid start is a distinct assertion under the commit that made it.
pub fn encode_node_history_prefix(shard_id: u16, node_id: NodeId, valid_from_ms: i64) -> Vec<u8> {
    let mut key = node_history_id_prefix(shard_id, node_id);
    key.reserve_exact(8 + 1 + 8);
    key.extend_from_slice(&crate::graph::edge::encode_valid_from_sortable(
        valid_from_ms,
    ));
    key.push(b':');
    key
}

/// Prefix of every assertion of one temporal node in one shard:
/// `nhist:<shard_id>:<node_id>:`, in valid_from then commit order.
pub fn node_history_id_prefix(shard_id: u16, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_HISTORY_KEY_LEN);
    key.extend_from_slice(NODE_HISTORY_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key
}

/// Prefix of every assertion of temporal nodes in one shard.
pub fn node_history_shard_prefix(shard_id: u16) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_HISTORY_PREFIX.len() + 3);
    key.extend_from_slice(NODE_HISTORY_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key
}

/// The identity of one assertion: the shard, node and valid start of the
/// version it states, and the commit that stated it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AssertionId {
    /// The shard holding the node.
    pub shard_id: u16,
    /// The node.
    pub node_id: NodeId,
    /// The valid start of the version stated.
    pub valid_from: i64,
    /// The commit that stated it.
    pub commit: u64,
}

/// Decode an assertion's key; `None` for any other key.
pub fn decode_node_history_key(key: &[u8]) -> Option<AssertionId> {
    let p = NODE_HISTORY_PREFIX.len();
    if key.len() != NODE_HISTORY_KEY_LEN
        || &key[..p] != NODE_HISTORY_PREFIX
        || key[p + 2] != b':'
        || key[p + 11] != b':'
        || key[p + 20] != b':'
    {
        return None;
    }
    Some(AssertionId {
        shard_id: u16::from_be_bytes(key[p..p + 2].try_into().ok()?),
        node_id: NodeId(u64::from_be_bytes(key[p + 3..p + 11].try_into().ok()?)),
        valid_from: crate::graph::edge::decode_valid_from_sortable(
            key[p + 12..p + 20].try_into().ok()?,
        ),
        commit: u64::from_be_bytes(key[p + 21..p + 29].try_into().ok()?),
    })
}

/// What a temporal version states of its valid time besides its start: where
/// it ends, exclusive (`None`: it holds for good), and whether it is a
/// deletion rather than a positive state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VersionBounds {
    /// The exclusive valid end; `None` for an unbounded one.
    pub valid_to: Option<i64>,
    /// The version states that the node was deleted.
    pub deleted: bool,
}

impl VersionBounds {
    /// The bounds `record` carries in its properties `valid_to` and
    /// `deleted`, given by field id (`None`: no record carries that name).
    /// A valid end is an integer or timestamp; any other value is no end.
    pub fn of(record: &NodeRecord, valid_to: Option<u32>, deleted: Option<u32>) -> Self {
        Self {
            valid_to: valid_to
                .and_then(|id| record.props.get(&id))
                .and_then(|value| match value {
                    PropertyValue::Int(t) | PropertyValue::Timestamp(t) => Some(*t),
                    _ => None,
                }),
            deleted: deleted
                .and_then(|id| record.props.get(&id))
                .is_some_and(|value| matches!(value, PropertyValue::Bool(true))),
        }
    }
}

/// The valid time over which an owner holds what it holds, half open: from
/// `from` (`None`: an ordinary node, holding it at every instant) up to
/// `to`, exclusive (`None`: for good).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidSpan {
    /// The first instant; `None` for no start.
    pub from: Option<i64>,
    /// The first instant after; `None` for no end.
    pub to: Option<i64>,
}

impl ValidSpan {
    /// Every instant: what an ordinary node holds a value over.
    pub const ALWAYS: Self = Self {
        from: None,
        to: None,
    };

    /// What the version starting at `valid_from` with `bounds` holds its
    /// state over; `None` for a deletion, which holds nothing.
    pub fn of_version(valid_from: i64, bounds: VersionBounds) -> Option<Self> {
        (!bounds.deleted).then_some(Self {
            from: Some(valid_from),
            to: bounds.valid_to,
        })
    }

    /// Whether some instant is in both: `[a, b)` and `[b, c)` share none.
    pub fn overlaps(&self, other: &Self) -> bool {
        let before = |from: Option<i64>, to: Option<i64>| match (from, to) {
            (Some(from), Some(to)) => from < to,
            _ => true,
        };
        // An empty span holds no instant.
        before(self.from, self.to)
            && before(other.from, other.to)
            && before(self.from, other.to)
            && before(other.from, self.to)
    }
}

/// What one assertion states of its version: its whole state as the commit
/// left it, with the valid time it holds over, or that the commit removed the
/// version.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeAssertion<'a> {
    /// The version's whole state.
    State {
        /// Its valid end and whether it is a deletion, stated by the
        /// assertion itself rather than read through a field dictionary.
        bounds: VersionBounds,
        /// The state, MessagePack-encoded as a node record.
        record: &'a [u8],
    },
    /// The version was removed.
    Removed,
}

/// Tag of [`NodeAssertion::Removed`] in its encoding.
const ASSERTION_REMOVED: u8 = 0;
/// Tag of [`NodeAssertion::State`] in its encoding, followed by its flags,
/// the valid end when one is flagged, and the record.
const ASSERTION_STATE: u8 = 1;
/// Flag: the version is a deletion.
const STATE_DELETED: u8 = 1;
/// Flag: a valid end follows, as a big-endian `i64`.
const STATE_ENDS: u8 = 1 << 1;

impl<'a> NodeAssertion<'a> {
    /// The assertion as stored.
    pub fn encode(&self) -> Vec<u8> {
        let Self::State { bounds, record } = self else {
            return vec![ASSERTION_REMOVED];
        };
        let mut flags = 0;
        if bounds.deleted {
            flags |= STATE_DELETED;
        }
        if bounds.valid_to.is_some() {
            flags |= STATE_ENDS;
        }
        let mut out = Vec::with_capacity(2 + size_of::<i64>() + record.len());
        out.push(ASSERTION_STATE);
        out.push(flags);
        if let Some(end) = bounds.valid_to {
            out.extend_from_slice(&end.to_be_bytes());
        }
        out.extend_from_slice(record);
        out
    }

    /// An encoded assertion, its record borrowed from `bytes`.
    ///
    /// # Errors
    ///
    /// The bytes are not an encoded assertion: an unknown tag or flag, a
    /// removal with trailing bytes, or a state cut short.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, UnknownAssertion> {
        match bytes {
            [ASSERTION_REMOVED] => Ok(Self::Removed),
            [ASSERTION_STATE, flags, rest @ ..] if flags & !(STATE_DELETED | STATE_ENDS) == 0 => {
                let (valid_to, record) = if flags & STATE_ENDS == 0 {
                    (None, rest)
                } else {
                    let (end, record) = rest
                        .split_first_chunk::<{ size_of::<i64>() }>()
                        .ok_or(UnknownAssertion)?;
                    (Some(i64::from_be_bytes(*end)), record)
                };
                Ok(Self::State {
                    bounds: VersionBounds {
                        valid_to,
                        deleted: flags & STATE_DELETED != 0,
                    },
                    record,
                })
            }
            _ => Err(UnknownAssertion),
        }
    }
}

/// Bytes that are no encoded [`NodeAssertion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("an assertion of the node history does not decode")]
pub struct UnknownAssertion;

/// The `(shard_id, node_id)` a node row's key belongs to, in either form: the
/// node's own key or one version of a temporal node.
pub fn decode_written_node(key: &[u8]) -> Option<(u16, NodeId)> {
    decode_node_key(key)
        .or_else(|| decode_temporal_node_key(key).map(|(shard_id, node_id, _)| (shard_id, node_id)))
}

/// Prefix matching every version of a given temporal `node_id` within a
/// shard: `node:<shard>:<node_id>:`. Use for full-version enumeration on a
/// temporal label (e.g. AS-OF reads, version history, post-delete invariant
/// checks).
pub fn temporal_node_id_prefix(shard_id: u16, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(NODE_KEY_PREFIX.len() + 2 + 1 + 8 + 1);
    key.extend_from_slice(NODE_KEY_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key
}

/// Pick the right node-key format for a write: temporal labels supply
/// `Some(valid_from_ms)` and get the per-version key; non-temporal labels
/// pass `None` and get the standard 16-byte key.
///
/// Mirror of `edgeprop_write_key` in the executor — the key-format choice
/// is centralised here so call sites stay declarative ("does this write
/// belong to a temporal label?" → pass the option) and never see the
/// 8-vs-17-byte branch directly.
pub fn node_write_key(shard_id: u16, node_id: NodeId, valid_from_ms: Option<i64>) -> Vec<u8> {
    match valid_from_ms {
        Some(vf) => encode_temporal_node_key(shard_id, node_id, vf),
        None => encode_node_key(shard_id, node_id),
    }
}

// -- Node record --

/// A node record stored in the `node:` partition.
///
/// Properties are stored with interned field IDs (u32 keys) rather than
/// string field names, achieving ~80% reduction in key storage.
///
/// In VALIDATED schema mode, undeclared properties are stored in `extra`
/// with string keys (no interning). Declared properties remain in `props`.
///
/// Nodes support multiple labels per OpenCypher spec: `(n:User:Admin)`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeRecord {
    /// The catalog identities of the labels the node stores: its type label
    /// first, then its own auxiliary labels in id order. The labels its type
    /// implies are the type's and are not stored
    /// ([`crate::schema::labels`]).
    pub labels: Vec<LabelId>,

    /// Properties keyed by interned field ID.
    /// Values are MessagePack-compatible via `PropertyValue`.
    #[serde(serialize_with = "serialize_sorted")]
    pub props: HashMap<u32, PropertyValue>,

    /// Overflow map for undeclared properties in VALIDATED schema mode.
    /// Uses string keys (no interning) to avoid polluting the field interner
    /// with ad-hoc property names. Empty/None in STRICT and FLEXIBLE modes.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_sorted_opt"
    )]
    pub extra: Option<HashMap<String, PropertyValue>>,
}

/// A property map serialised with its keys ascending, so equal records encode
/// to equal bytes whatever the map's iteration order: the rule the edge
/// property codec follows. It is still a MessagePack map and decodes as one.
struct SortedProps<'a, K>(&'a HashMap<K, PropertyValue>);

impl<K: Ord + Serialize> Serialize for SortedProps<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Records usually carry a handful of properties; sorting them inline
        // keeps the canonical order off the heap on the write path.
        let mut entries: smallvec::SmallVec<[(&K, &PropertyValue); 16]> = self.0.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        serializer.collect_map(entries)
    }
}

fn serialize_sorted<K: Ord + Serialize, S: serde::Serializer>(
    map: &HashMap<K, PropertyValue>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    SortedProps(map).serialize(serializer)
}

fn serialize_sorted_opt<K: Ord + Serialize, S: serde::Serializer>(
    map: &Option<HashMap<K, PropertyValue>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    map.as_ref().map(SortedProps).serialize(serializer)
}

/// A property value — alias for the full type system `Value` enum.
///
/// See `graph::types::Value` for all 12 supported types.
pub type PropertyValue = super::types::Value;

impl NodeRecord {
    /// Memory this decoded record holds: what a query budget charges for
    /// keeping it. A map's slots count their key and inline value with one
    /// control byte each; a value's own allocations come from
    /// [`super::types::Value::held_bytes`].
    pub fn held_bytes(&self) -> u64 {
        let value = core::mem::size_of::<PropertyValue>();
        // Each term is a size or capacity of memory that exists, so the sums
        // stay far below u64::MAX.
        let labels = self.labels.capacity() * core::mem::size_of::<LabelId>();
        let props = self.props.capacity() * (core::mem::size_of::<u32>() + value + 1);
        let extra = self.extra.as_ref().map_or(0, |extra| {
            extra.capacity() * (core::mem::size_of::<String>() + value + 1)
                + extra.keys().map(String::capacity).sum::<usize>()
        });
        let values: u64 = self
            .props
            .values()
            .chain(self.extra.iter().flat_map(|e| e.values()))
            .map(|v| v.held_bytes() - value as u64)
            .sum();
        (core::mem::size_of::<Self>() + labels + props + extra) as u64 + values
    }

    /// Create a new node record of type `label` with no properties.
    pub fn new(label: LabelId) -> Self {
        Self::with_labels(vec![label])
    }

    /// Create a node record storing `labels`, its type first.
    pub fn with_labels(labels: Vec<LabelId>) -> Self {
        Self {
            labels,
            props: HashMap::new(),
            extra: None,
        }
    }

    /// The primary label; `None` for a record without labels. The engine
    /// stores a node's single type label first whatever order the write
    /// named its labels in ([`crate::schema::labels::resolve_node_labels`]),
    /// so the first stored label is the primary one.
    pub fn primary_label(&self) -> Option<LabelId> {
        self.labels.first().copied()
    }

    /// Whether the record stores `label`: its type or one of its own
    /// auxiliary labels. A label its type implies is carried without being
    /// stored; [`crate::schema::labels::Membership`] answers for those.
    pub fn stores_label(&self, label: LabelId) -> bool {
        self.labels.contains(&label)
    }

    /// Add a label if not already stored.
    pub fn add_label(&mut self, label: LabelId) {
        if !self.stores_label(label) {
            self.labels.push(label);
        }
    }

    /// Remove a label. Returns true if the label was stored.
    pub fn remove_label(&mut self, label: LabelId) -> bool {
        let len_before = self.labels.len();
        self.labels.retain(|l| *l != label);
        self.labels.len() < len_before
    }

    /// Set a property by interned field ID.
    pub fn set(&mut self, field_id: u32, value: PropertyValue) {
        self.props.insert(field_id, value);
    }

    /// Get a property by interned field ID.
    pub fn get(&self, field_id: u32) -> Option<&PropertyValue> {
        self.props.get(&field_id)
    }

    /// Remove a property by interned field ID.
    pub fn remove(&mut self, field_id: u32) -> Option<PropertyValue> {
        self.props.remove(&field_id)
    }

    /// Set an undeclared property in the extra overflow map (VALIDATED mode).
    pub fn set_extra(&mut self, name: impl Into<String>, value: PropertyValue) {
        self.extra
            .get_or_insert_with(HashMap::new)
            .insert(name.into(), value);
    }

    /// Get an undeclared property from the extra overflow map.
    pub fn get_extra(&self, name: &str) -> Option<&PropertyValue> {
        self.extra.as_ref()?.get(name)
    }

    /// Remove an undeclared property from the extra overflow map. An emptied
    /// map goes back to `None`, so the record encodes as one that never had it.
    pub fn remove_extra(&mut self, name: &str) -> Option<PropertyValue> {
        let extra = self.extra.as_mut()?;
        let removed = extra.remove(name);
        if extra.is_empty() {
            self.extra = None;
        }
        removed
    }

    /// Serialize to MessagePack bytes.
    pub fn to_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(self)
    }

    /// Deserialize from MessagePack bytes.
    ///
    /// Handles both raw msgpack (legacy) and prefix-encoded format from the
    /// DocumentMerge operator (0x00 prefix = full NodeRecord).
    pub fn from_msgpack(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        if !data.is_empty() && data[0] == crate::graph::doc_delta::PREFIX_NODE_RECORD {
            // Prefix-encoded format (after DocumentMerge): strip 0x00 prefix.
            rmp_serde::from_slice(&data[1..])
        } else if crate::graph::doc_delta::is_delta_operand(data) {
            // This is a raw merge operand, not a full record — cannot decode.
            Err(rmp_serde::decode::Error::Syntax(
                "cannot decode DocDelta merge operand as NodeRecord".to_string(),
            ))
        } else {
            // Legacy: raw msgpack without prefix.
            rmp_serde::from_slice(data)
        }
    }

    /// The labels of a stored record, read without decoding its properties:
    /// the record is encoded as the array `[labels, props, extra?]`, so the
    /// labels are its first element and nothing after them is touched. What a
    /// scan filtering by label reads before deciding to decode a record whose
    /// properties may be large.
    ///
    /// # Errors
    ///
    /// The bytes are a document delta, or not a record.
    pub fn labels_from_msgpack(data: &[u8]) -> Result<Vec<LabelId>, rmp_serde::decode::Error> {
        use serde::Deserialize as _;
        let body = match data.first() {
            Some(&crate::graph::doc_delta::PREFIX_NODE_RECORD) => &data[1..],
            Some(
                &crate::graph::doc_delta::PREFIX_DOC_DELTA
                | &crate::graph::doc_delta::PREFIX_DOC_DELTA_0_10,
            ) => {
                return Err(rmp_serde::decode::Error::Syntax(
                    "cannot read labels from a DocDelta merge operand".to_string(),
                ));
            }
            _ => data,
        };
        let mut rest = body;
        rmp::decode::read_array_len(&mut rest)
            .map_err(|e| rmp_serde::decode::Error::Syntax(format!("record header: {e}")))?;
        let mut labels = rmp_serde::Deserializer::from_read_ref(rest);
        Vec::<LabelId>::deserialize(&mut labels)
    }

    /// The properties `fields` and the undeclared properties `names` of a
    /// stored record, every other value skipped unread, and no labels: what a
    /// reader that needs a few properties of a record whose other values may
    /// be large decodes. A property the record lacks is absent here too.
    ///
    /// # Errors
    ///
    /// The bytes are a document delta, or not a record.
    pub fn project_from_msgpack(
        data: &[u8],
        fields: &[u32],
        names: &[&str],
    ) -> Result<Self, rmp_serde::decode::Error> {
        let syntax = |what: &str, e: &dyn core::fmt::Display| {
            rmp_serde::decode::Error::Syntax(format!("record {what}: {e}"))
        };
        let body = match data.first() {
            Some(&crate::graph::doc_delta::PREFIX_NODE_RECORD) => &data[1..],
            Some(
                &crate::graph::doc_delta::PREFIX_DOC_DELTA
                | &crate::graph::doc_delta::PREFIX_DOC_DELTA_0_10,
            ) => {
                return Err(rmp_serde::decode::Error::Syntax(
                    "cannot decode DocDelta merge operand as NodeRecord".to_string(),
                ));
            }
            _ => data,
        };
        // `[labels, props, extra?]`, read in place: each value deserialized
        // or skipped advances `rest` past it.
        let mut rest = body;
        let len = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("header", &e))?;
        if len < 2 {
            return Err(syntax("header", &format_args!("{len} elements")));
        }
        skip_msgpack_value(&mut rest).map_err(|e| syntax("labels", &e))?;
        let count = rmp::decode::read_map_len(&mut rest).map_err(|e| syntax("properties", &e))?;
        let mut props = HashMap::with_capacity(fields.len().min(count as usize));
        for _ in 0..count {
            let field: u32 =
                rmp::decode::read_int(&mut rest).map_err(|e| syntax("property id", &e))?;
            if fields.contains(&field) {
                props.insert(
                    field,
                    take_value(&mut rest).map_err(|e| syntax("property", &e))??,
                );
            } else {
                skip_msgpack_value(&mut rest).map_err(|e| syntax("property", &e))?;
            }
        }
        let mut extra: Option<HashMap<String, PropertyValue>> = None;
        // Absent, or nil, when the record has no undeclared properties.
        if len > 2 && !names.is_empty() && rest.first() != Some(&0xc0) {
            let count =
                rmp::decode::read_map_len(&mut rest).map_err(|e| syntax("extra properties", &e))?;
            for _ in 0..count {
                let (name, tail) = rmp::decode::read_str_from_slice(rest)
                    .map_err(|e| syntax("extra property name", &e))?;
                rest = tail;
                if names.contains(&name) {
                    let value =
                        take_value(&mut rest).map_err(|e| syntax("extra property", &e))??;
                    extra
                        .get_or_insert_with(HashMap::new)
                        .insert(name.to_owned(), value);
                } else {
                    skip_msgpack_value(&mut rest).map_err(|e| syntax("extra property", &e))?;
                }
            }
        }
        Ok(Self {
            labels: Vec::new(),
            props,
            extra,
        })
    }
}

/// Heap bytes one entry of a decoded property map may take: its key and
/// value four times over, a hash map holding at least four slots and
/// growing to a little over twice what it holds, and its control bytes.
const DECODED_ENTRY: usize =
    4 * (core::mem::size_of::<PropertyValue>() + core::mem::size_of::<String>()) + 24;

/// Heap bytes one node of a decoded nested map takes: a `BTreeMap` node
/// holds room for eleven entries and twelve child edges, whatever it holds.
const DECODED_MAP_NODE: usize = 11
    * (core::mem::size_of::<PropertyValue>() + core::mem::size_of::<String>())
    + 12 * core::mem::size_of::<usize>()
    + 16;

impl NodeRecord {
    /// How many labels a stored record holds, read from its header without
    /// decoding them: what decoding them with
    /// [`Self::labels_from_msgpack`] allocates room for.
    ///
    /// # Errors
    ///
    /// As [`Self::labels_from_msgpack`].
    pub fn labels_len_from_msgpack(data: &[u8]) -> Result<usize, rmp_serde::decode::Error> {
        let syntax = |what: &str, e: &dyn core::fmt::Display| {
            rmp_serde::decode::Error::Syntax(format!("record {what}: {e}"))
        };
        let mut rest = match data.first() {
            Some(&crate::graph::doc_delta::PREFIX_NODE_RECORD) => &data[1..],
            Some(
                &crate::graph::doc_delta::PREFIX_DOC_DELTA
                | &crate::graph::doc_delta::PREFIX_DOC_DELTA_0_10,
            ) => {
                return Err(rmp_serde::decode::Error::Syntax(
                    "cannot read labels from a DocDelta merge operand".to_string(),
                ));
            }
            _ => data,
        };
        rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("header", &e))?;
        let len = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("labels", &e))?;
        // At most u32::MAX: fits a usize on every target the engine runs on.
        Ok(len as usize)
    }

    /// An upper bound of the heap bytes [`Self::project_from_msgpack`] takes
    /// for the same arguments, read from markers and lengths alone: what a
    /// reader holding to a memory budget reserves before decoding.
    ///
    /// # Errors
    ///
    /// As [`Self::project_from_msgpack`].
    pub fn projection_bound(
        data: &[u8],
        fields: &[u32],
        names: &[&str],
    ) -> Result<usize, rmp_serde::decode::Error> {
        Self::decoded_bound(data, Some((fields, names)))
    }

    /// An upper bound of the heap bytes [`Self::from_msgpack`] takes for
    /// `data`, read from markers and lengths alone: what a reader holding to
    /// a memory budget reserves before decoding a whole record.
    ///
    /// # Errors
    ///
    /// As [`Self::from_msgpack`].
    pub fn decode_bound(data: &[u8]) -> Result<usize, rmp_serde::decode::Error> {
        Self::decoded_bound(data, None)
    }

    /// The bound of [`Self::projection_bound`] for the properties `selected`
    /// names, or of [`Self::decode_bound`] for the whole record, its labels
    /// included, when it names none.
    fn decoded_bound(
        data: &[u8],
        selected: Option<(&[u32], &[&str])>,
    ) -> Result<usize, rmp_serde::decode::Error> {
        let syntax = |what: &str, e: &dyn core::fmt::Display| {
            rmp_serde::decode::Error::Syntax(format!("record {what}: {e}"))
        };
        let body = match data.first() {
            Some(&crate::graph::doc_delta::PREFIX_NODE_RECORD) => &data[1..],
            Some(
                &crate::graph::doc_delta::PREFIX_DOC_DELTA
                | &crate::graph::doc_delta::PREFIX_DOC_DELTA_0_10,
            ) => {
                return Err(rmp_serde::decode::Error::Syntax(
                    "cannot decode DocDelta merge operand as NodeRecord".to_string(),
                ));
            }
            _ => data,
        };
        let field_wanted = |field: u32| selected.is_none_or(|(fields, _)| fields.contains(&field));
        let name_wanted = |name: &str| selected.is_none_or(|(_, names)| names.contains(&name));
        let mut rest = body;
        let len = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("header", &e))?;
        if len < 2 {
            return Err(syntax("header", &format_args!("{len} elements")));
        }
        // Bounded by the record's length times a constant: no sum here can
        // approach usize::MAX for bytes that fit in memory.
        let mut bound = match selected {
            // A projection allocates its map for the fields it reads.
            Some((fields, _)) => {
                skip_msgpack_value(&mut rest).map_err(|e| syntax("labels", &e))?;
                fields.len() * DECODED_ENTRY
            }
            // A whole record allocates its labels exactly, as many as stored.
            None => {
                let labels =
                    rmp::decode::read_array_len(&mut rest).map_err(|e| syntax("labels", &e))?;
                for _ in 0..labels {
                    skip_msgpack_value(&mut rest).map_err(|e| syntax("label", &e))?;
                }
                labels as usize * core::mem::size_of::<LabelId>()
            }
        };
        let count = rmp::decode::read_map_len(&mut rest).map_err(|e| syntax("properties", &e))?;
        if selected.is_none() {
            bound += count as usize * DECODED_ENTRY;
        }
        for _ in 0..count {
            let field: u32 =
                rmp::decode::read_int(&mut rest).map_err(|e| syntax("property id", &e))?;
            let value = skip_msgpack_value(&mut rest).map_err(|e| syntax("property", &e))?;
            if field_wanted(field) {
                bound += value;
            }
        }
        let names_wanted = selected.is_none_or(|(_, names)| !names.is_empty());
        if len > 2 && names_wanted && rest.first() != Some(&0xc0) {
            let count =
                rmp::decode::read_map_len(&mut rest).map_err(|e| syntax("extra properties", &e))?;
            for _ in 0..count {
                let (name, tail) = rmp::decode::read_str_from_slice(rest)
                    .map_err(|e| syntax("extra property name", &e))?;
                rest = tail;
                let value =
                    skip_msgpack_value(&mut rest).map_err(|e| syntax("extra property", &e))?;
                if name_wanted(name) {
                    bound += name.len() + DECODED_ENTRY + value;
                }
            }
        }
        Ok(bound)
    }
}

/// Decode the property value `rest` starts with and advance past it. The
/// value's extent is found from its markers first and it is decoded from
/// that slice in place, so a string or binary is copied once, into the
/// value, never staged in a reader's buffer.
fn take_value(rest: &mut &[u8]) -> Result<Result<PropertyValue, rmp_serde::decode::Error>, String> {
    let start = *rest;
    skip_msgpack_value(rest)?;
    let value = &start[..start.len() - rest.len()];
    Ok(rmp_serde::from_slice(value))
}

/// Advance `rest` past one MessagePack value, nested ones included, reading
/// only markers and lengths: nothing is copied or allocated. Iterative, so a
/// deeply nested value cannot exhaust the stack. Returns an upper bound of
/// the heap bytes the value takes decoded as a [`PropertyValue`]: twice a
/// value's size for each element of a list (a list longer than its decoder
/// preallocates for grows by doubling), the nodes of each map, and its
/// string, binary and extension bytes.
fn skip_msgpack_value(rest: &mut &[u8]) -> Result<usize, String> {
    use rmp::Marker;

    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
        if rest.len() < n {
            return Err(format!("{n} bytes wanted, {} left", rest.len()));
        }
        let (head, tail) = rest.split_at(n);
        *rest = tail;
        Ok(head)
    }
    fn length(rest: &mut &[u8], width: usize) -> Result<usize, String> {
        let bytes = take(rest, width)?;
        // Big-endian, at most four bytes: fits a usize on every target.
        Ok(bytes.iter().fold(0usize, |n, b| (n << 8) | usize::from(*b)))
    }

    // Values still to skip: one, plus the elements each container adds.
    let mut pending: u64 = 1;
    // Each value adds at most a constant times the bytes it spans, so the
    // sum stays below a constant times the input's length.
    let mut bound = 0usize;
    while pending > 0 {
        pending -= 1;
        let marker = rmp::decode::read_marker(rest).map_err(|e| format!("{e:?}"))?;
        // Bytes following the marker, and the values a container holds.
        let (bytes, values) = match marker {
            Marker::FixPos(_) | Marker::FixNeg(_) | Marker::Null | Marker::True | Marker::False => {
                (0, 0)
            }
            Marker::U8 | Marker::I8 => (1, 0),
            Marker::U16 | Marker::I16 => (2, 0),
            Marker::U32 | Marker::I32 | Marker::F32 => (4, 0),
            Marker::U64 | Marker::I64 | Marker::F64 => (8, 0),
            Marker::FixStr(n) => (usize::from(n), 0),
            Marker::Str8 | Marker::Bin8 => (length(rest, 1)?, 0),
            Marker::Str16 | Marker::Bin16 => (length(rest, 2)?, 0),
            Marker::Str32 | Marker::Bin32 => (length(rest, 4)?, 0),
            Marker::FixArray(n) => (0, u64::from(n)),
            Marker::Array16 => (0, length(rest, 2)? as u64),
            Marker::Array32 => (0, length(rest, 4)? as u64),
            Marker::FixMap(n) => (0, 2 * u64::from(n)),
            Marker::Map16 => (0, 2 * length(rest, 2)? as u64),
            Marker::Map32 => (0, 2 * length(rest, 4)? as u64),
            // An extension: its type byte, then its data.
            Marker::FixExt1 => (2, 0),
            Marker::FixExt2 => (3, 0),
            Marker::FixExt4 => (5, 0),
            Marker::FixExt8 => (9, 0),
            Marker::FixExt16 => (17, 0),
            Marker::Ext8 => (length(rest, 1)? + 1, 0),
            Marker::Ext16 => (length(rest, 2)? + 1, 0),
            Marker::Ext32 => (length(rest, 4)? + 1, 0),
            Marker::Reserved => return Err("reserved marker 0xc1".into()),
        };
        take(rest, bytes)?;
        bound += bytes;
        if values > 0 {
            // Every value takes at least one byte: a container declaring
            // more than the bytes left is malformed, refused before its
            // declared size counts for anything.
            if values > rest.len() as u64 {
                return Err(format!(
                    "{values} values declared, {} bytes left",
                    rest.len()
                ));
            }
            // At most the bytes left, so each product below fits a usize.
            let elements = values as usize;
            bound += match marker {
                Marker::FixMap(_) | Marker::Map16 | Marker::Map32 => {
                    // A node at least half full past the first two.
                    ((elements / 2).div_ceil(5) + 2) * DECODED_MAP_NODE
                }
                _ => 2 * elements * core::mem::size_of::<PropertyValue>(),
            };
        }
        pending += values;
    }
    Ok(bound)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
