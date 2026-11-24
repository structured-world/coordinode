//! Document deltas wait for no rule but the one they were written under.
//!
//! A nested write is stored as a delta the engine applies when the node is
//! read or its tree compacted. 0.10.1 walked a delta's path through maps
//! only, and made a map of whatever else stood in its way; this build walks
//! lists by position and replaces nothing. A delta of 0.10.1 not yet folded
//! into its record would therefore make another document here than the one
//! 0.10.1 served, so this build never applies one: its operands carry
//! another mark.
//!
//! A delta that sets or removes a whole property walks no path and means
//! the same under both: it is carried over under this build's mark, in the
//! trees and in the journal, by the migrations that rewrite those. A delta
//! that walks a path cannot be carried without the document it was written
//! against, as 0.10.1 would have read it. A store holding one is refused
//! here, first, before anything of it is changed: it is brought forward
//! once 0.10.1 has folded its deltas into the records, by a compaction of
//! its node tree past the retention window. A record 0.10.1 already folded
//! is data like any other and is carried as it stands.

use std::path::Path;

use anyhow::{Context as _, bail};
use coordinode_core::graph::doc_delta::{DocDelta, PREFIX_DOC_DELTA, PREFIX_DOC_DELTA_0_10};
use coordinode_core::txn::frame::{DecodeLimits, decode_proposal, encode_proposal};
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::oplog::OplogOp;

use super::unit_namespace::name_unit;
use crate::{Backup, Finding, Migration, oplog, stores};

pub(super) const MIGRATION: Migration = Migration {
    name: "document-deltas",
    summary: "a store holding nested writes 0.10.1 has not folded into their records is refused",
    effect: crate::Effect::Refuses,
    survey,
    apply,
};

/// What a merge operand of a node is to this build.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Operand {
    /// Not an operand of 0.10.1: left as it is.
    Current,
    /// A whole-property delta of 0.10.1, under this build's mark.
    Carried(Vec<u8>),
    /// A delta of 0.10.1 that walks a path, or one that does not read.
    Refused,
}

/// Read `operand`, a merge operand of the node partition as stored without
/// a revision stamp.
pub(super) fn classify(operand: &[u8]) -> Operand {
    let Some((&PREFIX_DOC_DELTA_0_10, body)) = operand.split_first() else {
        return Operand::Current;
    };
    match DocDelta::decode(body) {
        Ok(DocDelta::SetProperty { .. } | DocDelta::RemoveProperty { .. }) => {
            let mut carried = Vec::with_capacity(operand.len());
            carried.push(PREFIX_DOC_DELTA);
            carried.extend_from_slice(body);
            Operand::Carried(carried)
        }
        _ => Operand::Refused,
    }
}

/// `operand` as this build stores it.
///
/// # Errors
///
/// The operand is a delta of 0.10.1 that walks a path.
pub(super) fn carried(operand: &[u8]) -> anyhow::Result<Option<Vec<u8>>> {
    match classify(operand) {
        Operand::Current => Ok(None),
        Operand::Carried(carried) => Ok(Some(carried)),
        Operand::Refused => bail!(
            "a nested write of 0.10.1 not folded into its record: this build reads its path \
             by other rules and does not apply it"
        ),
    }
}

/// `frame`, a unit that names its namespace, with every whole-property
/// delta of 0.10.1 it carries under this build's mark; `None` when it
/// carries none.
///
/// # Errors
///
/// The frame does not read, or carries a delta of 0.10.1 that walks a path.
pub(super) fn carry_unit(frame: &[u8]) -> anyhow::Result<Option<Vec<u8>>> {
    let mut unit = decode_proposal(frame, &DecodeLimits::DEFAULT)
        .map_err(|e| anyhow::anyhow!("a unit frame that does not read: {e}"))?;
    let mut changed = false;
    for mutation in &mut unit.mutations {
        if let Mutation::Merge {
            partition: PartitionId::Node,
            operand,
            ..
        } = mutation
            && let Some(carried) = carried(operand)?
        {
            *operand = carried;
            changed = true;
        }
    }
    if !changed {
        return Ok(None);
    }
    let new = encode_proposal(&unit).map_err(|e| anyhow::anyhow!("encode the unit: {e}"))?;
    let read = decode_proposal(&new, &DecodeLimits::DEFAULT)
        .map_err(|e| anyhow::anyhow!("the unit, once carried, does not read: {e}"))?;
    if read != unit {
        bail!("the unit, once carried, reads as another unit");
    }
    Ok(Some(new))
}

/// The endpoints a store's trees are read under.
fn store_config(store: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        store,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// How many deltas of 0.10.1 that walk a path the node tree at the top of
/// `store` holds, and the key of the first: none for a store that keeps no
/// tree there. The tree is read as it stands: its directory keeps every
/// file, name and byte.
fn refused_in_tree(store: &Path) -> anyhow::Result<(usize, Option<Vec<u8>>)> {
    let name = Partition::Node.name();
    if !store.join(name).is_dir() {
        return Ok((0, None));
    }
    let mut refused = 0;
    let mut first = None;
    coordinode_storage::engine::rebuild::scan_tree_versions(
        &store_config(store),
        Partition::Node,
        Path::new(name),
        &mut |version| {
            if version.operand && classify(version.value) == Operand::Refused {
                refused += 1;
                first.get_or_insert_with(|| version.key.to_vec());
            }
            Ok(())
        },
    )
    .with_context(|| format!("read the node tree of {}", store.display()))?;
    Ok((refused, first))
}

/// How many units of the journal segment at `path` carry a delta of 0.10.1
/// that walks a path.
fn refused_in_segment(path: &Path) -> anyhow::Result<usize> {
    let segment = oplog::read(path)?;
    let mut refused = 0;
    for entry in &segment.entries {
        for op in &entry.ops {
            let OplogOp::Unit { frame } = op else {
                continue;
            };
            // A unit of 0.10.1 names no namespace yet, and reads once it does.
            let named = name_unit(frame)
                .with_context(|| format!("log entry {} in {}", entry.index, path.display()))?;
            let unit = decode_proposal(named.as_deref().unwrap_or(frame), &DecodeLimits::DEFAULT)
                .map_err(|e| {
                anyhow::anyhow!(
                    "a unit of log entry {} in {} does not read: {e}",
                    entry.index,
                    path.display()
                )
            })?;
            let walks = unit.mutations.iter().any(|mutation| {
                matches!(
                    mutation,
                    Mutation::Merge { partition: PartitionId::Node, operand, .. }
                        if classify(operand) == Operand::Refused
                )
            });
            refused += usize::from(walks);
        }
    }
    Ok(refused)
}

fn survey(data: &Path) -> anyhow::Result<Vec<Finding>> {
    let mut findings = Vec::new();
    // The journal first: it is read as a file, and what it holds is the
    // same refusal as an operand still in the tree.
    for path in oplog::segment_files(data)? {
        let refused = refused_in_segment(&path)?;
        if refused > 0 {
            findings.push(Finding {
                path,
                detail: format!("{refused} units with a nested write 0.10.1 has not folded"),
            });
        }
    }
    for store in stores(data)? {
        let (refused, first) = refused_in_tree(&store)?;
        if refused > 0 {
            findings.push(Finding {
                path: store,
                detail: format!(
                    "{refused} nested writes 0.10.1 has not folded into their records, the \
                     first of node key {:02x?}",
                    first.unwrap_or_default()
                ),
            });
        }
    }
    Ok(findings)
}

/// Refuse the store: nothing of it is changed.
fn apply(finding: &Finding, _backup: &Backup) -> anyhow::Result<()> {
    bail!(
        "{} is not brought forward: {}. This build reads the path of a nested write by other \
         rules than 0.10.1 and does not apply one written by it. Nothing was changed. Let \
         0.10.1 fold these writes into their records and let go of the journal that holds \
         them (a compaction of the node tree past the retention window and a snapshot that \
         purges the log, with no nested write after them), then run the migration again",
        finding.path.display(),
        finding.detail
    )
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
