//! Restoring lost payloads from wherever a whole copy of each is left.
//!
//! The catalog names every payload a reader can resolve to, so it says what
//! the store must hold, and a payload's key names its bytes by digest, so a
//! copy proves itself wherever it is found: in the tree, or in a checkpoint,
//! which may lack the ones published since. One generation of a content is
//! never rewritten, so no copy of it is older than another.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use coordinode_core::graph::blob::{
    CATALOG_PREFIX, CatalogEntry, PAYLOAD_PREFIX, RETIRED_PREFIX, STAGING_PREFIX, ScopedContent,
    StagingRecord, catalog_key, decode_payload_key, decode_retired_key, decode_staging_key,
    payload_key,
};

use super::{BlobError, BlobStore};
use crate::engine::core::{ContentRow, ContentWriter, KeyRange, StorageEngine};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{Rebuild, RebuildRefusal};
use crate::error::{StorageError, StorageResult, printable_key};

/// The catalog keys from the first bound to the second, both included.
type CatalogRange = (Vec<u8>, Vec<u8>);

/// Restore the payloads the store at `engine` lost: those in `ranges` when
/// the loss is known to lie in them, any otherwise. `damaged` says the tree
/// holds files that do not read, and is replaced whole, with every payload it
/// must hold, as is one owed a rebuild by now; it is only added to otherwise.
/// A payload the tree lacks is taken from the `checkpoint`.
///
/// Refused with [`RebuildRefusal::ContentLost`] when a payload the catalog
/// names is whole in neither: every one that is left stays readable, and the
/// repair stays owed. The records of the BlobStore must be whole.
///
/// # Errors
///
/// A record does not decode, the checkpoint cannot be opened, or a read or a
/// write fails.
pub fn repair_payloads(
    engine: &StorageEngine,
    checkpoint: Option<&Path>,
    ranges: Option<&[KeyRange]>,
    damaged: bool,
) -> StorageResult<Rebuild> {
    let copy = match checkpoint {
        Some(dir) => engine.content_copy(dir)?,
        None => None,
    };
    engine.repair_content(Partition::Blob, ranges, damaged, |writer| {
        let given = give_payloads(engine, copy.as_ref(), writer);
        // What was given to a new tree goes with it, and what comes after the
        // place the walk ended at was not looked at.
        match &given {
            Ok(None) => {}
            Ok(Some(_)) if !writer.wants_all() => {}
            Ok(Some(_)) => fence_lost_uploads(engine)?,
            Err(_) => {
                if let Err(e) = fence_lost_uploads(engine) {
                    tracing::error!(error = %e, "blob uploads were not checked for a lost payload");
                }
            }
        }
        given
    })
}

/// Fence every upload whose payload the tree does not have whole. Called when
/// the tree stays as it is, still holding the set of trees alone: published
/// later, such an upload would name bytes no reader gets.
fn fence_lost_uploads(engine: &StorageEngine) -> StorageResult<()> {
    for (key, upload) in uploaded_payloads(engine, None)? {
        let (content, _) =
            decode_payload_key(&key).ok_or_else(|| undecodable(&key, &"not a payload key"))?;
        if let Some(upload) = upload
            && !matches!(
                stored_payload(engine, &key, &content)?,
                ContentRow::Read(..)
            )
        {
            fence(engine, upload)?;
        }
    }
    Ok(())
}

/// Give `writer` the payload of every catalog entry in its ranges, and those
/// no entry names yet or any more: of an addition to the tree only the
/// uploads'.
fn give_payloads(
    engine: &StorageEngine,
    copy: Option<&StorageEngine>,
    writer: &mut ContentWriter<'_>,
) -> StorageResult<Option<RebuildRefusal>> {
    let mut unnamed = uploaded_payloads(engine, writer.ranges())?;
    if writer.wants_all() {
        add_retired_payloads(engine, &mut unnamed)?;
    }
    let mut lost = false;
    for (first, last) in catalog_ranges(writer.ranges()) {
        for entry in engine.range_scan(Partition::BlobRef, &first, &last)? {
            let (key, value) = entry.into_owned()?;
            let (content, generation) = named_by(&key, &value)?;
            let payload = payload_key(&content, generation);
            lost |= !give_unnamed_before(engine, copy, &mut unnamed, Some(&payload), writer)?;
            if lost && writer.wants_all() {
                // The new tree is given up: the old one stays.
                return Ok(Some(RebuildRefusal::ContentLost));
            }
            unnamed.remove(&payload);

            if !give_named(engine, copy, &payload, &content, writer)? {
                report_lost(&content, generation);
                lost = true;
                if writer.wants_all() {
                    return Ok(Some(RebuildRefusal::ContentLost));
                }
            }
        }
    }
    lost |= !give_unnamed_before(engine, copy, &mut unnamed, None, writer)?;
    Ok(lost.then_some(RebuildRefusal::ContentLost))
}

/// Give the `payload` a catalog entry names, from the store or the copy.
/// `false` when neither has it whole.
fn give_named(
    engine: &StorageEngine,
    copy: Option<&StorageEngine>,
    payload: &[u8],
    content: &ScopedContent,
    writer: &mut ContentWriter<'_>,
) -> StorageResult<bool> {
    let mut found = stored_payload(engine, payload, content)?;
    if matches!(found, ContentRow::Read(..)) && !writer.wants_all() {
        return Ok(true);
    }
    if let (ContentRow::Damaged | ContentRow::Absent, Some(copy)) = (&found, copy) {
        found = stored_payload(copy, payload, content)?;
    }
    let ContentRow::Read(bytes, revision) = found else {
        return Ok(false);
    };
    writer.write(payload, &bytes, Some(revision))?;
    Ok(true)
}

/// Give the payloads of `unnamed` whose keys come before `end`, every one
/// without an end, and take them out of it. `false` when one is lost: a new
/// tree is given up at the first.
fn give_unnamed_before(
    engine: &StorageEngine,
    copy: Option<&StorageEngine>,
    unnamed: &mut BTreeMap<Vec<u8>, Option<u64>>,
    end: Option<&Vec<u8>>,
    writer: &mut ContentWriter<'_>,
) -> StorageResult<bool> {
    let mut whole = true;
    while let Some(next) = unnamed.first_entry()
        && end.is_none_or(|end| next.key() < end)
    {
        let (key, upload) = next.remove_entry();
        if !give_unnamed(engine, copy, &key, upload, writer)? {
            whole = false;
            if writer.wants_all() {
                break;
            }
        }
    }
    Ok(whole)
}

fn report_lost(content: &ScopedContent, generation: u64) {
    tracing::error!(
        content = %content.content,
        generation,
        "no whole copy of a blob payload is left"
    );
}

/// The keys of the payloads the uploads not published yet wrote, those in
/// `ranges` when given, each with the id its upload is staged under.
fn uploaded_payloads(
    engine: &StorageEngine,
    ranges: Option<&[KeyRange]>,
) -> StorageResult<BTreeMap<Vec<u8>, Option<u64>>> {
    let wanted = |key: &Vec<u8>| {
        ranges.is_none_or(|ranges| ranges.iter().any(|(min, max)| min <= key && key <= max))
    };
    let mut keys = BTreeMap::new();
    for guard in engine.prefix_scan(Partition::BlobRef, STAGING_PREFIX)? {
        let (key, value) = guard.into_owned()?;
        let id = decode_staging_key(&key).ok_or_else(|| undecodable(&key, &"not an upload"))?;
        let staged = StagingRecord::from_msgpack(&value).map_err(|e| undecodable(&key, &e))?;
        keys.extend(
            staged
                .contents
                .iter()
                .filter(|item| item.writes)
                .map(|item| payload_key(&item.content, item.generation))
                .filter(wanted)
                .map(|key| (key, Some(id))),
        );
    }
    Ok(keys)
}

/// Add to `keys` those of the retired copies awaiting their cleanup.
fn add_retired_payloads(
    engine: &StorageEngine,
    keys: &mut BTreeMap<Vec<u8>, Option<u64>>,
) -> StorageResult<()> {
    for guard in engine.prefix_scan(Partition::BlobRef, RETIRED_PREFIX)? {
        let key = guard.key()?;
        let (content, generation) =
            decode_retired_key(&key).ok_or_else(|| undecodable(&key, &"not a retired copy"))?;
        keys.entry(payload_key(&content, generation))
            .or_insert(None);
    }
    Ok(())
}

/// Give the payload at `key`, of the upload staged as `upload` or of a
/// retired copy, from wherever a whole copy is left. `false` when none is and
/// the catalog has come to name it.
///
/// An upload holds the set of trees from before its record commits until its
/// payloads are in the tree, and the repair has the set alone: a payload that
/// is not there is lost, or was never written before a crash, and nothing
/// writes it any more. Its upload is fenced, as an expired one is, before the
/// repair is done. A retired copy is owed to nobody.
fn give_unnamed(
    engine: &StorageEngine,
    copy: Option<&StorageEngine>,
    key: &[u8],
    upload: Option<u64>,
    writer: &mut ContentWriter<'_>,
) -> StorageResult<bool> {
    let (content, generation) =
        decode_payload_key(key).ok_or_else(|| undecodable(key, &"not a payload key"))?;
    if let ContentRow::Read(bytes, revision) = stored_payload(engine, key, &content)? {
        if writer.wants_all() {
            writer.write(key, &bytes, Some(revision))?;
        }
        return Ok(true);
    }
    if let Some(copy) = copy
        && let ContentRow::Read(bytes, revision) = stored_payload(copy, key, &content)?
    {
        writer.write(key, &bytes, Some(revision))?;
        return Ok(true);
    }
    let Some(upload) = upload else {
        return Ok(true);
    };
    fence(engine, upload)?;
    // The upload publishes no more: the catalog names the payload now if it
    // did so before.
    let entry_key = catalog_key(&content);
    let published = match engine.get(Partition::BlobRef, &entry_key)? {
        Some(entry) => named_by(&entry_key, &entry)?.1 == generation,
        None => false,
    };
    if published {
        report_lost(&content, generation);
    }
    Ok(!published)
}

/// Have the upload staged as `upload` publish no more.
fn fence(engine: &StorageEngine, upload: u64) -> StorageResult<()> {
    let oracle = engine.oracle().ok_or(StorageError::NoCommitTimestamp)?;
    let store = BlobStore::direct(Arc::new(engine.clone()), oracle);
    let fenced = store.abandon(upload).map_err(|e| match e {
        BlobError::Storage(e) => e,
        other => StorageError::Io(format!("fence the blob upload {upload}: {other}")),
    })?;
    if fenced {
        tracing::warn!(
            staging_id = upload,
            "a blob upload lost its payload before it was published and must be made again"
        );
    }
    Ok(())
}

/// What `store` has at `key`: bytes that are not the `content` the key names
/// are a damaged payload.
fn stored_payload(
    store: &StorageEngine,
    key: &[u8],
    content: &ScopedContent,
) -> StorageResult<ContentRow> {
    Ok(match store.content_row(Partition::Blob, key)? {
        ContentRow::Read(bytes, _) if !content.content.matches(&bytes) => ContentRow::Damaged,
        row => row,
    })
}

/// The content and generation the catalog entry at `key` publishes.
fn named_by(key: &[u8], value: &[u8]) -> StorageResult<(ScopedContent, u64)> {
    let content = key
        .strip_prefix(CATALOG_PREFIX)
        .filter(|rest| rest.len() == ScopedContent::ENCODED_LEN)
        .and_then(ScopedContent::decode)
        .ok_or_else(|| undecodable(key, &"not a catalog key"))?;
    let entry = CatalogEntry::from_msgpack(value).map_err(|e| undecodable(key, &e))?;
    Ok((content, entry.eligible.generation))
}

/// Where the catalog names the payloads whose keys lie in `ranges`: both
/// trees order their keys by content. The whole of it without ranges, or
/// with one whose ends are no payload keys.
fn catalog_ranges(ranges: Option<&[KeyRange]>) -> Vec<CatalogRange> {
    let end = |payload: &[u8]| {
        let content = payload
            .strip_prefix(PAYLOAD_PREFIX)?
            .get(..ScopedContent::ENCODED_LEN)?;
        Some([CATALOG_PREFIX, content].concat())
    };
    ranges
        .and_then(|ranges| {
            ranges
                .iter()
                .map(|(min, max)| Some((end(min)?, end(max)?)))
                .collect()
        })
        .unwrap_or_else(|| {
            let last = [CATALOG_PREFIX, &[0xFF; ScopedContent::ENCODED_LEN]].concat();
            vec![(CATALOG_PREFIX.to_vec(), last)]
        })
}

fn undecodable(key: &[u8], why: &dyn core::fmt::Display) -> StorageError {
    StorageError::Serialization(format!("blob record {}: {why}", printable_key(key)))
}
