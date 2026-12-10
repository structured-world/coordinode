//! From release 0.13: the versions of temporal nodes move into their
//! timeline, and the history of what each commit stated of a version moves
//! into per-commit blocks.
//!
//! Release 0.13 keeps each version of a temporal node beside nodes' own
//! records, in the node partition, under its version key, and keeps every
//! assertion of the history as one independent full record. This build keeps
//! the versions in the node history partition under the same keys, and an
//! assertion as a directory entry naming an entry of a block its commit
//! wrote.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context as _;
use coordinode_core::graph::node::{
    NodeId, NodeRecord, VersionBounds, decode_node_history_key, decode_temporal_node_key,
};
use coordinode_core::graph::node_history::{
    BlockBuilder, BlockError, DirectoryValue, Generation, block_key,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

use crate::{Backup, Effect, Finding, Migration};

/// The migrations of the step from 0.13.
pub static MIGRATIONS: &[Migration] = &[Migration {
    name: "temporal-node-timeline",
    summary: "move temporal node versions into their timeline and history assertions into \
              per-commit blocks",
    effect: Effect::Rewrites,
    survey,
    apply,
}];

/// What one 0.13 assertion stated of its version.
#[derive(Debug, Clone, PartialEq)]
enum OldAssertion {
    /// The version's whole state, with its bounds.
    State(VersionBounds, NodeRecord),
    /// The version was removed.
    Removed,
}

/// Tags and flags of a 0.13 assertion: a removal is the tag alone; a state
/// is the tag, flags, the valid end when flagged (big-endian `i64`), and the
/// record.
const OLD_REMOVED: u8 = 0;
const OLD_STATE: u8 = 1;
const OLD_DELETED: u8 = 1;
const OLD_ENDS: u8 = 1 << 1;

/// Decode a 0.13 assertion; `None` for bytes in any other shape (one of
/// this build's directory entries among them).
fn decode_old(bytes: &[u8]) -> anyhow::Result<Option<OldAssertion>> {
    Ok(match bytes {
        [OLD_REMOVED] => Some(OldAssertion::Removed),
        [OLD_STATE, flags, rest @ ..] if flags & !(OLD_DELETED | OLD_ENDS) == 0 => {
            let (valid_to, record) = if flags & OLD_ENDS == 0 {
                (None, rest)
            } else {
                let (end, record) = rest
                    .split_first_chunk::<{ size_of::<i64>() }>()
                    .context("a 0.13 history assertion cut short")?;
                (Some(i64::from_be_bytes(*end)), record)
            };
            let record = NodeRecord::from_msgpack(record)
                .map_err(|e| anyhow::anyhow!("a 0.13 history assertion's record: {e}"))?;
            Some(OldAssertion::State(
                VersionBounds {
                    valid_to,
                    deleted: flags & OLD_DELETED != 0,
                },
                record,
            ))
        }
        _ => None,
    })
}

/// Every namespace engine of the store at `dir`, the store opened once: the
/// one it opens bound to and every other live namespace of its catalog.
fn namespace_engines(dir: &Path) -> anyhow::Result<Vec<StorageEngine>> {
    let store = crate::open_store(dir)?;
    let own = store.namespace();
    let others = store
        .deployment()
        .live_namespaces()
        .with_context(|| format!("read the namespaces of {}", dir.display()))?;
    let mut engines = Vec::with_capacity(others.len() + 1);
    for (ns, name) in others {
        if ns != own {
            engines.push(
                store
                    .deployment()
                    .engine(ns)
                    .with_context(|| format!("open namespace {name} of {}", dir.display()))?,
            );
        }
    }
    engines.push(store);
    Ok(engines)
}

/// What of the 0.13 shape one namespace holds: versions beside nodes' own
/// records, and assertions held as full records.
fn old_shape(engine: &StorageEngine) -> anyhow::Result<(u64, u64)> {
    let mut versions = 0u64;
    for row in engine.prefix_scan(Partition::Node, b"node:")? {
        let (key, _) = row.into_inner().context("read a node row")?;
        if decode_temporal_node_key(&key).is_some() {
            versions += 1;
        }
    }
    let mut assertions = 0u64;
    for row in engine.prefix_scan(
        Partition::NodeHistory,
        coordinode_core::graph::node::NODE_HISTORY_PREFIX,
    )? {
        let (key, value) = row.into_inner().context("read a history assertion")?;
        if decode_node_history_key(&key).is_some() && decode_old(&value)?.is_some() {
            assertions += 1;
        }
    }
    Ok((versions, assertions))
}

fn survey(data: &Path) -> anyhow::Result<Vec<Finding>> {
    let mut findings = Vec::new();
    for dir in crate::stores(data)? {
        let mut versions = 0u64;
        let mut assertions = 0u64;
        for engine in namespace_engines(&dir)? {
            let (v, a) = old_shape(&engine)?;
            versions += v;
            assertions += a;
        }
        if versions > 0 || assertions > 0 {
            findings.push(Finding {
                path: dir,
                detail: format!(
                    "{versions} temporal node versions beside node records, {assertions} history \
                     assertions as full records"
                ),
            });
        }
    }
    Ok(findings)
}

/// Keep every file of the store at `dir` under `backup` before it is written.
fn keep_store(dir: &Path, backup: &Backup) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("list {}", dir.display()))? {
        let entry = entry.with_context(|| format!("list {}", dir.display()))?;
        let path = entry.path();
        let kind = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?;
        if kind.is_dir() {
            if path.file_name() != Some(std::ffi::OsStr::new(crate::BACKUP_DIR)) {
                keep_store(&path, backup)?;
            }
        } else if kind.is_file() {
            backup.keep(&path)?;
        }
    }
    Ok(())
}

fn apply(finding: &Finding, backup: &Backup) -> anyhow::Result<()> {
    keep_store(&finding.path, backup)?;
    let engines = namespace_engines(&finding.path)?;
    for engine in &engines {
        move_versions(engine)?;
        rewrite_assertions(engine)?;
    }
    for engine in &engines {
        engine
            .persist()
            .with_context(|| format!("persist {}", finding.path.display()))?;
    }
    Ok(())
}

/// Move every version of a temporal node from the node partition into the
/// timeline, under the same key.
fn move_versions(engine: &StorageEngine) -> anyhow::Result<()> {
    let mut moved: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for row in engine.prefix_scan(Partition::Node, b"node:")? {
        let (key, value) = row.into_inner().context("read a node row")?;
        if decode_temporal_node_key(&key).is_some() {
            moved.push((key.to_vec(), value.to_vec()));
        }
    }
    for (key, value) in moved {
        engine.put(Partition::NodeHistory, &key, &value)?;
        engine.delete(Partition::Node, &key)?;
    }
    Ok(())
}

/// The assertions one commit made of one node, by valid start.
type CommitStates = BTreeMap<i64, OldAssertion>;

/// Rewrite every assertion held as a full record into a block entry of its
/// commit, the record's key now naming that entry.
fn rewrite_assertions(engine: &StorageEngine) -> anyhow::Result<()> {
    let mut by_commit: BTreeMap<(u16, NodeId, u64), CommitStates> = BTreeMap::new();
    for row in engine.prefix_scan(
        Partition::NodeHistory,
        coordinode_core::graph::node::NODE_HISTORY_PREFIX,
    )? {
        let (key, value) = row.into_inner().context("read a history assertion")?;
        let Some(id) = decode_node_history_key(&key) else {
            continue;
        };
        if let Some(old) = decode_old(&value)? {
            by_commit
                .entry((id.shard_id, id.node_id, id.commit))
                .or_default()
                .insert(id.valid_from, old);
        }
    }
    for ((shard, node, commit), states) in by_commit {
        write_commit(engine, shard, node, commit, &states)?;
    }
    Ok(())
}

/// Write the blocks of one commit's assertions of one node and the directory
/// entries naming them, as the commit itself writes them in this build.
fn write_commit(
    engine: &StorageEngine,
    shard: u16,
    node: NodeId,
    commit: u64,
    states: &CommitStates,
) -> anyhow::Result<()> {
    let block_err = |e: BlockError| anyhow::anyhow!("build a history block: {e}");
    let limits = engine.history_block_limits();
    let mut parts = vec![BlockBuilder::new(limits)];
    let mut directory = Vec::with_capacity(states.len());
    for (start, state) in states {
        let push = |builder: &mut BlockBuilder| match state {
            OldAssertion::State(bounds, record) => {
                builder.push_state(*start, None, record, *bounds)
            }
            OldAssertion::Removed => builder.push_removed(*start, None),
        };
        let last = parts.len() - 1;
        match push(&mut parts[last]) {
            Err(BlockError::Full) if !parts[last].is_empty() => {
                parts.push(BlockBuilder::new(limits));
                let last = parts.len() - 1;
                push(&mut parts[last]).map_err(block_err)?;
            }
            other => other.map_err(block_err)?,
        }
        let last = parts.len() - 1;
        directory.push((
            *start,
            DirectoryValue::Block {
                generation: Generation::Own,
                part: u16::try_from(last).context("too many blocks for one commit")?,
                entry: u16::try_from(parts[last].len() - 1)
                    .context("too many entries in a block")?,
            },
        ));
    }
    for (part, builder) in parts.iter().enumerate() {
        let part = u16::try_from(part).context("too many blocks for one commit")?;
        engine.put(
            Partition::NodeHistory,
            &block_key(shard, node, part, commit),
            &builder.encode().map_err(block_err)?,
        )?;
    }
    for (start, value) in directory {
        let mut key = coordinode_core::graph::node::encode_node_history_prefix(shard, node, start);
        key.extend_from_slice(&commit.to_be_bytes());
        engine.put(Partition::NodeHistory, &key, &value.encode())?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
