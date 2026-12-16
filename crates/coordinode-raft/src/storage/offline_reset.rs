//! What a stopped member's consensus records and log segments hold, read
//! without changing them: the evidence an offline reset of a one-member
//! group's log decides from.

use std::io;
use std::path::PathBuf;

use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::oplog::SegmentReader;

use super::{
    KEY_CATCH_UP, KEY_COMMITTED, KEY_MEMBER, KEY_PURGED, KEY_SM_MEMBERSHIP, KEY_VOTE, LogId,
    MemberBinding, StoredMembership, Vote, load_stored, raft_oplog_dirs,
};

/// One segment file of the log, as its complete entries read.
#[derive(Debug, Clone)]
pub struct SegmentSurvey {
    /// The file.
    pub path: PathBuf,
    /// Whether an open set it aside as continuing the log past a hole.
    pub set_aside: bool,
    /// `(index, term)` of each complete entry, ascending.
    pub entries: Vec<(u64, u64)>,
    /// `(index, voters)` of each membership entry.
    pub memberships: Vec<(u64, Vec<u64>)>,
    /// Indexes of the blank entries a leader appends as its term starts.
    pub blanks: Vec<u64>,
}

/// A stopped member's consensus records and log, as the disk holds them.
#[derive(Debug, Clone)]
pub struct Survey {
    /// The member and group the records are of.
    pub member: Option<MemberBinding>,
    /// The voters of the membership the state machine last applied.
    pub voters: Vec<u64>,
    /// The entry that membership was applied from.
    pub membership_at: Option<LogId>,
    /// The member's vote.
    pub vote: Option<Vote>,
    /// The commit point recorded.
    pub committed: Option<LogId>,
    /// The last entry purged from the log.
    pub purged: Option<LogId>,
    /// The highest committed entry recorded as lost.
    pub catch_up: Option<LogId>,
    /// The last entry every partition tree holds: the state the data is in.
    pub applied: Option<LogId>,
    /// Every segment file, in index order.
    pub segments: Vec<SegmentSurvey>,
    /// The consensus records the member-local journal still holds, oldest
    /// first: `(journal index, HLC timestamp, key, value read)`.
    pub record_history: Vec<(u64, u64, String, String)>,
}

/// A consensus record's value, read for the operator.
fn describe_record(key: &[u8], value: Option<&[u8]>) -> String {
    let Some(value) = value else {
        return "deleted".to_string();
    };
    let decoded = match key {
        KEY_VOTE => rmp_serde::from_slice::<Vote>(value).map(|v| format!("{v:?}")),
        KEY_SM_MEMBERSHIP => rmp_serde::from_slice::<StoredMembership>(value).map(|m| {
            format!(
                "log_id={:?} voters={:?}",
                m.log_id(),
                m.membership().voter_ids().collect::<Vec<_>>()
            )
        }),
        _ => rmp_serde::from_slice::<LogId>(value).map(|id| format!("{id:?}")),
    };
    decoded.unwrap_or_else(|_| format!("{} bytes", value.len()))
}

/// The consensus records written through the member-local journal at
/// `dir`, oldest first.
fn record_history(dir: &std::path::Path) -> Result<Vec<(u64, u64, String, String)>, io::Error> {
    use coordinode_storage::oplog::OplogOp;
    let mut files = match std::fs::read_dir(dir) {
        Ok(listing) => listing
            .map(|item| item.map(|item| item.path()))
            .collect::<Result<Vec<_>, _>>()?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    files.sort();
    let mut history = Vec::new();
    for path in files {
        if !path.to_string_lossy().ends_with(".bin") {
            continue;
        }
        for entry in SegmentReader::scan_without_footer(&path, 0)
            .map_err(|e| io::Error::other(format!("read journal {path:?}: {e}")))?
        {
            for op in &entry.ops {
                let (key, value) = match op {
                    OplogOp::Insert { key, value, .. } => (key, Some(value.as_slice())),
                    OplogOp::Delete { key, .. } => (key, None),
                    _ => continue,
                };
                if key.starts_with(b"raft:") {
                    history.push((
                        entry.index,
                        entry.ts,
                        String::from_utf8_lossy(key).into_owned(),
                        describe_record(key, value),
                    ));
                }
            }
        }
    }
    Ok(history)
}

/// Read what the stopped member's store `engine` holds of its consensus
/// state, changing nothing.
///
/// # Errors
///
/// A record cannot be read or decoded, or a segment cannot be read.
pub fn survey(engine: &StorageEngine) -> Result<Survey, io::Error> {
    let raft = |key: &[u8]| load_stored::<LogId>(engine, Partition::Raft, key);
    let membership: Option<StoredMembership> =
        load_stored(engine, Partition::Deployment, KEY_SM_MEMBERSHIP)?;
    let coverage = engine
        .raft_coverage()
        .map_err(|e| io::Error::other(format!("read raft coverage: {e}")))?;
    let applied = match coverage.resume_point() {
        Some((_, payload)) if !payload.is_empty() => Some(
            rmp_serde::from_slice::<LogId>(payload)
                .map_err(|e| io::Error::other(format!("raft coverage base log id: {e}")))?,
        ),
        _ => None,
    };
    let dirs = raft_oplog_dirs(engine, 0)?;
    // `<endpoint>/oplog/0`: the member-local journal is `<endpoint>/local-journal/0`.
    let journal = dirs
        .active
        .parent()
        .and_then(std::path::Path::parent)
        .map(|endpoint| endpoint.join("local-journal").join("0"));
    let mut segments = Vec::new();
    for dir in dirs.all {
        let listing = match std::fs::read_dir(&dir) {
            Ok(listing) => listing,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for item in listing {
            let path = item?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if !name.starts_with("oplog-") {
                continue;
            }
            let set_aside = name.ends_with(".beyond-gap");
            if !set_aside && !name.ends_with(".bin") {
                continue;
            }
            let mut entries = Vec::new();
            let mut memberships = Vec::new();
            let mut blanks = Vec::new();
            for entry in SegmentReader::scan_without_footer(&path, 0)
                .map_err(|e| io::Error::other(format!("read segment {path:?}: {e}")))?
            {
                entries.push((entry.index, entry.term));
                let index = entry.index;
                match super::LogStore::oplog_to_entry(entry)?.payload {
                    openraft::entry::EntryPayload::Membership(m) => {
                        memberships.push((index, m.voter_ids().collect()));
                    }
                    openraft::entry::EntryPayload::Blank => blanks.push(index),
                    openraft::entry::EntryPayload::Normal(_) => {}
                }
            }
            segments.push(SegmentSurvey {
                path,
                set_aside,
                entries,
                memberships,
                blanks,
            });
        }
    }
    segments.sort_by_key(|s| s.entries.first().map_or(u64::MAX, |&(index, _)| index));
    Ok(Survey {
        member: load_stored(engine, Partition::Raft, KEY_MEMBER)?,
        voters: membership
            .as_ref()
            .map(|m| m.membership().voter_ids().collect())
            .unwrap_or_default(),
        membership_at: membership.as_ref().and_then(|m| *m.log_id()),
        vote: load_stored(engine, Partition::Raft, KEY_VOTE)?,
        committed: raft(KEY_COMMITTED)?,
        purged: raft(KEY_PURGED)?,
        catch_up: raft(KEY_CATCH_UP)?,
        applied,
        segments,
        record_history: match journal {
            Some(dir) => record_history(&dir)?,
            None => Vec::new(),
        },
    })
}
