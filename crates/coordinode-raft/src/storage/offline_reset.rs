//! What a stopped member's consensus records and log segments hold, read
//! without changing them: the evidence an offline reset of a one-member
//! group's log decides from.

use std::io;
use std::path::PathBuf;

use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::oplog::SegmentReader;

use super::{
    ConsensusBinding, KEY_CATCH_UP, KEY_COMMITTED, KEY_MEMBER, KEY_PURGED, KEY_SM_INSTALLED,
    KEY_SM_MEMBERSHIP, KEY_VOTE, LocalSync, LocalWrite, LogId, MemberBinding, SnapshotMembership,
    StoredMembership, Vote, load_stored, raft_oplog_dirs, refresh_promises,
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
    /// The last complete entry.
    pub last: Option<LogId>,
}

/// A stopped member's consensus records and log, as the disk holds them.
#[derive(Debug, Clone)]
pub struct Survey {
    /// The member and group the records are of.
    pub member: Option<MemberBinding>,
    /// The voters of the membership the member stands at: the one applied
    /// last, by an entry or a whole snapshot.
    pub voters: Vec<u64>,
    /// The entry that membership is of.
    pub membership_at: Option<LogId>,
    /// Every voter the records name: [`Self::voters`], and those of a
    /// snapshot whose install did not finish, which the member never applied.
    /// Each may hold what this member lacks.
    pub known_voters: Vec<u64>,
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
    let members = |m: &StoredMembership| {
        format!(
            "log_id={:?} voters={:?}",
            m.log_id(),
            m.membership().voter_ids().collect::<Vec<_>>()
        )
    };
    let decoded = match key {
        KEY_VOTE => rmp_serde::from_slice::<Vote>(value).map(|v| format!("{v:?}")),
        KEY_SM_MEMBERSHIP => rmp_serde::from_slice::<StoredMembership>(value).map(|m| members(&m)),
        KEY_SM_INSTALLED => rmp_serde::from_slice::<SnapshotMembership>(value).map(|m| {
            format!(
                "snapshot of the entries below {}: {}; before it: {}",
                m.next,
                members(&m.installed),
                members(&m.before)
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
    let applied = super::applied_point(engine)?;
    let membership = super::stored_membership(engine, applied)?;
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
            let mut last = None;
            for entry in SegmentReader::scan_without_footer(&path, 0)
                .map_err(|e| io::Error::other(format!("read segment {path:?}: {e}")))?
            {
                entries.push((entry.index, entry.term));
                let index = entry.index;
                let entry = super::LogStore::oplog_to_entry(entry)?;
                last = Some(entry.log_id);
                match entry.payload {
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
                last,
            });
        }
    }
    segments.sort_by_key(|s| s.entries.first().map_or(u64::MAX, |&(index, _)| index));
    Ok(Survey {
        member: load_stored(engine, Partition::Raft, KEY_MEMBER)?,
        voters: membership
            .iter()
            .flat_map(|m| m.membership().voter_ids())
            .collect(),
        membership_at: membership.as_ref().and_then(|m| *m.log_id()),
        known_voters: super::known_voters(engine)?.into_iter().collect(),
        // A vote left of a history whose beginning is lost may not be the
        // last one given: it names no term to go on from.
        vote: if engine.member_records_lost() {
            None
        } else {
            load_stored(engine, Partition::Raft, KEY_VOTE)?
        },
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

/// What a reset of a one-member group's log does, read from a [`Survey`]:
/// nothing is written to make it.
///
/// The member resumes from the state its data is in. The log is declared
/// purged and committed one past every index the log or the records name, so
/// no position handed out before the reset names a later entry: a change
/// cursor at or below it is refused by the log as no longer held, and new
/// entries begin past it.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The member reset.
    pub member: MemberBinding,
    /// The last entry the data holds: the state the member resumes from.
    pub recovery_point: LogId,
    /// The highest entry the log or the member's records name.
    pub highest: LogId,
    /// The entries past the recovery point the reset gives up, first and
    /// last index; their effects are not in the data.
    pub given_up: (u64, u64),
    /// How many of them a segment still holds whole.
    pub held_unapplied: u64,
    /// Where the log is purged and committed to after the reset.
    pub floor: LogId,
    /// The segment files the reset removes.
    pub segments: Vec<PathBuf>,
}

/// Why no reset can be made from what the store holds.
#[derive(Debug, thiserror::Error)]
pub enum Refusal {
    /// The store holds no member records.
    #[error("the store holds no consensus member records: it is not a group member's store")]
    NoMember,
    /// Other voters hold the group's log.
    #[error(
        "the group's voters known to this member are {voters:?}: the others may hold the log, \
         and this member catches up from them instead"
    )]
    OtherVoters {
        /// [`Survey::known_voters`].
        voters: Vec<u64>,
    },
    /// No applied point is recorded, so no state of the data can be named.
    #[error("the data records no applied entry: no state of it can be resumed from")]
    NoAppliedPoint,
    /// The member never voted, so no term can be named.
    #[error("the member holds no vote")]
    NoVote,
    /// The data holds every entry named anywhere.
    #[error(
        "nothing to reset: the data holds every entry the log and the records name (through \
         index {applied})"
    )]
    NothingLost {
        /// The last applied index.
        applied: u64,
    },
    /// The store changed between the report and the reset.
    #[error("the store changed since the reset was planned; plan it again")]
    Changed,
    /// Reading or writing the store failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// The reset `survey` allows.
///
/// # Errors
///
/// A [`Refusal`] naming what keeps the reset from being safe.
pub fn plan(survey: &Survey) -> Result<Plan, Refusal> {
    let member = survey.member.ok_or(Refusal::NoMember)?;
    if survey
        .known_voters
        .iter()
        .any(|&voter| voter != member.node)
    {
        return Err(Refusal::OtherVoters {
            voters: survey.known_voters.clone(),
        });
    }
    let recovery_point = survey.applied.ok_or(Refusal::NoAppliedPoint)?;
    if survey.vote.is_none() {
        return Err(Refusal::NoVote);
    }
    let highest = [survey.committed, survey.purged, survey.catch_up]
        .into_iter()
        .chain(survey.segments.iter().map(|segment| segment.last))
        .flatten()
        .chain(std::iter::once(recovery_point))
        .max_by_key(|id| id.index)
        .unwrap_or(recovery_point);
    if highest.index <= recovery_point.index {
        return Err(Refusal::NothingLost {
            applied: recovery_point.index,
        });
    }
    let given_up = (recovery_point.index + 1, highest.index);
    let held: std::collections::BTreeSet<u64> = survey
        .segments
        .iter()
        .flat_map(|segment| segment.entries.iter().map(|&(index, _)| index))
        .filter(|index| (given_up.0..=given_up.1).contains(index))
        .collect();
    Ok(Plan {
        member,
        recovery_point,
        highest,
        given_up,
        held_unapplied: held.len() as u64,
        floor: LogId::new(highest.leader_id, highest.index + 1),
        segments: survey
            .segments
            .iter()
            .map(|segment| segment.path.clone())
            .collect(),
    })
}

/// Carry `plan` out on the stopped member's store `engine`, after checking
/// the store still yields the same plan.
///
/// Each step leaves a store that opens: the data first claims the floor (an
/// open then finds the log behind the data and its loss record covered by
/// it), then the records name the floor, then the segments it covers go.
///
/// # Errors
///
/// [`Refusal::Changed`] when the store no longer yields `plan`; a refusal of
/// the new plan; a write that fails.
pub fn apply(engine: &StorageEngine, plan_made: &Plan) -> Result<(), Refusal> {
    let now = plan(&survey(engine)?)?;
    if now != *plan_made {
        return Err(Refusal::Changed);
    }
    let floor = plan_made.floor;
    let encoded = rmp_serde::to_vec(&floor).map_err(|e| io::Error::other(e.to_string()))?;
    engine
        .reset_raft_coverage(floor.index + 1, &encoded)
        .map_err(|e| io::Error::other(format!("record the data as covering the floor: {e}")))?;
    engine
        .commit_local(
            vec![
                LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_PURGED.to_vec(),
                    value: encoded.clone(),
                },
                LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_COMMITTED.to_vec(),
                    value: encoded,
                },
                LocalWrite::Delete {
                    partition: Partition::Raft,
                    key: KEY_CATCH_UP.to_vec(),
                },
            ],
            LocalSync::BeforeUse,
        )
        .map_err(|e| io::Error::other(format!("record the floor: {e}")))?;
    match engine
        .consensus_binding()
        .map_err(|e| io::Error::other(e.to_string()))?
    {
        ConsensusBinding::Bound(incarnation) => refresh_promises(engine, &incarnation)?,
        ConsensusBinding::Unbound | ConsensusBinding::Unnamed => {
            return Err(
                io::Error::other("a member's store whose consensus log is not bound").into(),
            );
        }
    }
    let mut dirs = std::collections::BTreeSet::new();
    for path in &plan_made.segments {
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io::Error::other(format!("remove {path:?}: {e}")).into()),
        }
        if let Some(dir) = path.parent() {
            dirs.insert(dir.to_path_buf());
        }
    }
    // The removals are durable once their directories are synced. Windows
    // has no directory sync (a directory does not open as a file there); a
    // removal is as durable as the file system makes it.
    #[cfg(unix)]
    for dir in dirs {
        std::fs::File::open(&dir)
            .and_then(|handle| handle.sync_all())
            .map_err(|e| io::Error::other(format!("sync {dir:?}: {e}")))?;
    }
    #[cfg(not(unix))]
    let _ = dirs;
    Ok(())
}
