//! The engine format of a data directory, and its migration on open.
//!
//! A directory records the engine format that wrote it in a marker file on
//! its primary endpoint. A release opens a directory of its own format, and
//! migrates one written by the format just before it, once and in one
//! direction: every step of [`MIGRATIONS`] that starts at the directory's
//! format runs, and the marker moves only once the whole open has succeeded
//! ([`settle`]), so a crash part way, or an open that refuses the directory
//! for another reason, leaves the old marker and repeats the step next time.
//! A directory of any other format is refused by name and left untouched.
//! A directory with data and no marker was written before the marker
//! existed, which is format 0.
//!
//! An offline restore claims empty directories with a second marker naming
//! the image it installs ([`begin_restore`]) and removes it once the image
//! is durable ([`finish_restore`]); meanwhile every other open is refused,
//! so a restore cut short is run again rather than served half installed.

use std::path::{Path, PathBuf};

use crate::engine::config::{Durability, StorageConfig};
use crate::error::{StorageError, StorageResult};

pub mod implications;
pub mod timeline;

/// Name of the marker file in the primary endpoint's directory.
pub const MARKER_FILE: &str = "ENGINE_FORMAT";

/// One step of directory migration: turns a directory written by format
/// `from` into one of format `from + 1`. A step is idempotent, since an open
/// that ends before the marker moves runs it again.
pub struct MigrationStep {
    /// The format the step reads.
    pub from: u32,
    /// Rewrite the directory at the path in place.
    pub migrate: fn(&Path) -> StorageResult<()>,
}

/// Every migration this release ships, at most one per source format. None
/// leads into this release's format: membership records carry each member's
/// node identity, which no earlier directory records, and before the first
/// supported release an older directory is refused rather than converted.
pub static MIGRATIONS: &[MigrationStep] = &[
    // A test build runs up to two formats past this release's, so a suite
    // can take a directory through an intermediate version.
    #[cfg(feature = "test-format-bump")]
    MigrationStep {
        from: coordinode_core::version::ENGINE_FORMAT_VERSION,
        migrate: no_change,
    },
    #[cfg(feature = "test-format-bump")]
    MigrationStep {
        from: coordinode_core::version::ENGINE_FORMAT_VERSION + 1,
        migrate: no_change,
    },
];

#[cfg(feature = "test-format-bump")]
fn no_change(_: &Path) -> StorageResult<()> {
    Ok(())
}

/// What opening a directory did to its format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatOpen {
    /// No durable directory to mark: every endpoint is volatile.
    Volatile,
    /// A new directory, now marked with the current format.
    Created,
    /// Already in the current format.
    Current {
        /// What the marker records of the store's layout as the open found
        /// it.
        layout: MarkerLayout,
    },
    /// Already in the current format, with a marker that does not record all
    /// of the layout: this open read the store for the rest, which
    /// [`settle`] records after the open succeeds.
    Examined {
        /// The directory read.
        dir: PathBuf,
        /// Whether the store is one a crash may lose whole, whose marker
        /// needs no sync.
        disposable: bool,
    },
    /// Migrated from the named format to the current one; the marker moves
    /// when [`settle`] is called after the open succeeds.
    Migrated {
        /// The directory migrated.
        dir: PathBuf,
        /// The format the directory was in.
        from: u32,
        /// The format it is in now.
        to: u32,
        /// What the old marker recorded of the store's layout, which the
        /// step leaves as it was.
        layout: MarkerLayout,
    },
}

/// What a format marker records of the store's layout beyond its format
/// number, each established by reading the store and its log, or true of a
/// directory this build made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerLayout {
    /// All this build reads a store by: [`Self::Timeline`], and every
    /// declared `IMPLIES` is recorded under the label it implies
    /// ([`IMPLICATIONS_LINE`]).
    TimelineAndImplications,
    /// Every temporal node version lies in its timeline and every history
    /// assertion in its directory ([`TIMELINE_LINE`]), as a release keeping
    /// no records of implications writes it. Nothing is said of those: the
    /// next open reads the schema for them once.
    Timeline,
    /// Not established: a store whose layout an open has not read yet, or
    /// files written from a source this build has not judged (a stream from
    /// a peer, a restored image). The next open reads it once.
    Unverified,
}

/// Record what an open established of its directory, once it has succeeded:
/// the format a migration reached, or the layout the open read. The marker is
/// charged to `footprints`. Nothing to do for any other outcome.
///
/// # Errors
///
/// The marker cannot be written.
pub fn settle(
    opened: &FormatOpen,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    match opened {
        FormatOpen::Migrated {
            dir, to, layout, ..
        } => write_marker(dir, *to, *layout, footprints),
        FormatOpen::Examined { dir, disposable } => {
            let layout = MarkerLayout::TimelineAndImplications;
            if *disposable {
                return write_disposable_marker(dir, layout);
            }
            let runs = coordinode_core::version::engine_format_version();
            write_marker(dir, runs, layout, footprints)
        }
        FormatOpen::Volatile | FormatOpen::Created | FormatOpen::Current { .. } => Ok(()),
    }
}

/// Remove the claims a published restore left in `dirs`
/// ([`Prepared::left_by_published`]), once the open that found them has
/// succeeded.
///
/// # Errors
///
/// A claim cannot be removed.
pub fn clear_published(dirs: &[PathBuf]) -> StorageResult<()> {
    dirs.iter().try_for_each(|dir| remove_claim(dir))
}

/// Name of the file in each durable endpoint directory that whoever owns
/// the store there, an open engine or a restore, holds locked.
pub const LOCK_FILE: &str = "STORE_LOCK";

/// Exclusive holds on a configuration's durable endpoint directories: whoever
/// has them owns the store there until they are dropped. An open engine
/// keeps them for its lifetime.
#[derive(Debug, Default)]
pub struct DirectoryLocks(Vec<std::fs::File>);

/// What preparing the directories for an engine open found, and the holds
/// the engine keeps.
#[derive(Debug)]
pub struct Prepared {
    /// What happened to the primary directory's format.
    pub format: FormatOpen,
    /// The holds on every durable endpoint directory.
    pub locks: DirectoryLocks,
    /// The secondary directories a published restore left its claim in,
    /// which [`clear_published`] removes after the open succeeds.
    pub left_by_published: Vec<PathBuf>,
}

/// Bring the configured directories to an open: take every durable
/// endpoint's hold, refuse a directory holding an unfinished restore, and
/// bring the primary to the engine format this process runs (mark a new
/// one, migrate one of the previous format, refuse any other). Called first
/// thing by every engine open.
///
/// # Errors
///
/// [`StorageError::StoreInUse`] when another open or a restore holds a
/// directory; [`StorageError::RestoreIncomplete`]; a format refusal.
pub fn prepare(config: &StorageConfig) -> StorageResult<Prepared> {
    let dirs = durable_dirs(config);
    for &dir in &dirs {
        std::fs::create_dir_all(dir).map_err(|e| io_at("create", dir, e))?;
    }
    let resolved = canonical(&dirs)?;
    let mut locks = DirectoryLocks::default();
    // The lock files this open created: a refused open removes them, so a
    // store it refuses (another format, an unfinished restore) is left as
    // it found it.
    let mut created = Vec::new();
    for &dir in &dirs {
        let path = dir.join(LOCK_FILE);
        let existed = path.exists();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(|e| io_at("open", &path, e))?;
        if !existed {
            created.push(path.clone());
        }
        match hold(dir, file) {
            Ok(file) => locks.0.push(file),
            Err(e) => return Err(release_created(locks, &created, e)),
        }
    }
    match prepare_held(config, &dirs, &resolved) {
        Ok((format, left_by_published)) => Ok(Prepared {
            format,
            locks,
            left_by_published,
        }),
        Err(e) => Err(release_created(locks, &created, e)),
    }
}

/// Let go of `locks` and remove the lock files of `created`, then hand back
/// `refusal`: what a refused open leaves behind is what it found.
fn release_created(
    locks: DirectoryLocks,
    created: &[PathBuf],
    refusal: StorageError,
) -> StorageError {
    drop(locks);
    for path in created {
        if let Err(e) = std::fs::remove_file(path) {
            tracing::warn!(path = %path.display(), error = %e, "a refused open left its lock file");
        }
    }
    refusal
}

/// The checks [`prepare`] makes holding every directory ([`examine`]), then
/// what they decided: a new primary marked, the previous format migrated. A
/// store whose layout was read and the claims a published restore left are
/// returned as found: the open may still refuse the store, which then stays
/// as it is.
fn prepare_held(
    config: &StorageConfig,
    dirs: &[&Path],
    resolved: &[PathBuf],
) -> StorageResult<(FormatOpen, Vec<PathBuf>)> {
    let examined = examine(config, dirs, resolved)?;
    let runs = coordinode_core::version::engine_format_version();
    let format = match (examined.format, dirs.first()) {
        (FormatDecision::Volatile, _) | (_, None) => FormatOpen::Volatile,
        // What the marker did not record was read by the examination.
        (
            FormatDecision::Current {
                layout: MarkerLayout::Unverified | MarkerLayout::Timeline,
            },
            Some(&primary),
        ) => FormatOpen::Examined {
            dir: primary.to_path_buf(),
            disposable: config.disposable,
        },
        (decision, Some(&primary)) => carry_out(primary, runs, decision)?,
    };
    let left_by_published = examined
        .left_by_published
        .into_iter()
        .map(Path::to_path_buf)
        .collect();
    Ok((format, left_by_published))
}

/// What reading a directory's marker decides of its format, before
/// anything is written.
enum FormatDecision<'s> {
    /// No durable directory: every endpoint is volatile.
    Volatile,
    /// An empty directory, made a store of this format by the open.
    Create,
    /// A store of this format, with what its marker records of its layout.
    Current { layout: MarkerLayout },
    /// A store of the format before this one, which `step` brings forward.
    Migrate {
        step: &'s MigrationStep,
        from: u32,
        layout: MarkerLayout,
    },
}

/// The format decision for `dir`, whose marker reads `marker`.
///
/// # Errors
///
/// [`StorageError::RevisionsMissing`] for this format without the revisions
/// line; [`StorageError::UnsupportedFormat`] for a format no step leads
/// from.
fn decide_format<'s>(
    dir: &Path,
    marker: Option<Marker>,
    runs: u32,
    steps: &'s [MigrationStep],
) -> StorageResult<FormatDecision<'s>> {
    let marker = match marker {
        Some(marker) => marker,
        None if is_empty(dir)? => return Ok(FormatDecision::Create),
        None => Marker {
            format: 0,
            revisions: false,
            layout: MarkerLayout::Unverified,
        },
    };
    let found = marker.format;
    if found == runs {
        // A directory of this format whose records were written without
        // their revisions: its values would be read with a stamp they do
        // not carry, so it is refused before anything is read.
        if !marker.revisions {
            return Err(StorageError::RevisionsMissing {
                path: dir.display().to_string(),
            });
        }
        return Ok(FormatDecision::Current {
            layout: marker.layout,
        });
    }
    let refuse = || StorageError::UnsupportedFormat {
        path: dir.display().to_string(),
        found,
        runs,
    };
    // Format numbering starts at 1, so `runs - 1` exists.
    if found != runs - 1 {
        return Err(refuse());
    }
    let step = steps.iter().find(|s| s.from == found).ok_or_else(refuse)?;
    Ok(FormatDecision::Migrate {
        step,
        from: found,
        layout: marker.layout,
    })
}

/// Carry out `decision` on `dir` for format `runs`: the writes the
/// decision calls for, nothing else.
fn carry_out(dir: &Path, runs: u32, decision: FormatDecision<'_>) -> StorageResult<FormatOpen> {
    Ok(match decision {
        FormatDecision::Volatile => FormatOpen::Volatile,
        FormatDecision::Create => {
            std::fs::create_dir_all(dir).map_err(|e| io_at("create", dir, e))?;
            // Before the footprints are measured: open charges the marker
            // with the rest of the directory. A directory this build makes
            // holds nothing of an earlier layout.
            write_marker(
                dir,
                runs,
                MarkerLayout::TimelineAndImplications,
                &crate::engine::footprint::Footprints::default(),
            )?;
            FormatOpen::Created
        }
        FormatDecision::Current { layout } => FormatOpen::Current { layout },
        FormatDecision::Migrate { step, from, layout } => {
            tracing::info!(dir = %dir.display(), from, to = runs, "migrating the data directory");
            (step.migrate)(dir)?;
            FormatOpen::Migrated {
                dir: dir.to_path_buf(),
                from,
                to: runs,
                layout,
            }
        }
    })
}

/// What the checks of an open found of its directories, nothing written.
struct Examined<'d> {
    /// The primary's format decision; a store of this format has been read
    /// for whatever of its layout the marker does not record.
    format: FormatDecision<'static>,
    /// The claims a published restore left, which an open removes once its
    /// checks have passed.
    left_by_published: Vec<&'d Path>,
}

/// Every check an open makes before it writes, writing nothing: an
/// unfinished restore or another set's claim refuses, the primary's marker
/// (read once) decides the format, a store on another endpoint refuses a new
/// one, a tree outside the sets refuses, and a
/// store of this format is read for what its marker does not record: a row
/// of the earlier temporal layout, an implication without its record.
///
/// # Errors
///
/// [`StorageError::RestoreIncomplete`], [`StorageError::RestoreTarget`], a
/// format refusal, [`StorageError::PrimaryMoved`],
/// [`StorageError::UnsupportedLayout`],
/// [`StorageError::PreTimelineLayout`],
/// [`StorageError::ImplicationUnrecorded`], or a directory, tree or log that
/// cannot be read.
fn examine<'d>(
    config: &StorageConfig,
    dirs: &[&'d Path],
    resolved: &[PathBuf],
) -> StorageResult<Examined<'d>> {
    let primary = dirs.first().copied();
    // A partial image is never served: only the restore installing it opens
    // the directories until that restore has finished, which the primary's
    // claim tells. A secondary's claim outlives it by a moment and binds the
    // directory to its whole set: removed by an open of that set, refused
    // to any other.
    if let Some(primary) = primary
        && let Some(claim) = read_claim(primary)?
    {
        return Err(StorageError::RestoreIncomplete {
            path: primary.display().to_string(),
            image: claim.image,
        });
    }
    let marker = match primary {
        Some(primary) => parse_marker(primary)?,
        None => None,
    };
    // The claim writes the primary's format marker after the primary's
    // claim, so a secondary claim beside a marked, unclaimed primary is one
    // a published restore left; beside an unmarked primary it is a claim cut
    // short before the primary's.
    let published = marker.is_some();
    let mut left_by_published = Vec::new();
    for &dir in dirs {
        match read_claim(dir)? {
            None => {}
            Some(claim) if claim.endpoints == resolved && published => left_by_published.push(dir),
            Some(claim) if claim.endpoints == resolved => {
                return Err(StorageError::RestoreIncomplete {
                    path: dir.display().to_string(),
                    image: claim.image,
                });
            }
            Some(_) => {
                return Err(StorageError::RestoreTarget {
                    path: dir.display().to_string(),
                    reason: "it belongs to a restore into another set of directories".into(),
                });
            }
        }
    }
    // The format first: a store of another format is refused for that,
    // whatever its layout. One of this format whose trees lie outside the
    // sets is refused before anything is read of it.
    let format = match primary {
        Some(primary) => decide_format(
            primary,
            marker,
            coordinode_core::version::engine_format_version(),
            MIGRATIONS,
        )?,
        None => FormatDecision::Volatile,
    };
    if let (FormatDecision::Create, Some(primary)) = (&format, primary) {
        refuse_store_elsewhere(config, primary)?;
    }
    for &dir in dirs {
        refuse_flat_layout(dir)?;
    }
    // A store whose marker does not record its temporal layout is read
    // whole, its trees and its log: one holding a row of the earlier layout
    // is refused.
    if let (
        FormatDecision::Current {
            layout: MarkerLayout::Unverified,
        },
        Some(primary),
    ) = (&format, primary)
        && let Some(found) = timeline::find_pre_timeline_row(config)?
    {
        return Err(found.refusal(primary));
    }
    // One whose marker does not record its implications is read for one the
    // label it implies has no record of, its schema trees and its log.
    if let (
        FormatDecision::Current {
            layout: MarkerLayout::Unverified | MarkerLayout::Timeline,
        },
        Some(primary),
    ) = (&format, primary)
        && let Some(found) = implications::find_unrecorded_implication(config)?
    {
        return Err(found.refusal(primary));
    }
    Ok(Examined {
        format,
        left_by_published,
    })
}

/// Whether an open of the store `config` names would get past every check
/// it makes before it writes: its restore claims, its engine
/// format and revisions, the placement of its trees, its temporal layout and
/// the records of its implications. Reads only, writes nothing, records nothing: what a tool that
/// reports on a stopped server's directories asks. A directory an open
/// would create or migrate passes, unless another endpoint keeps a store. It
/// says nothing about what the open
/// finds past these checks.
///
/// # Errors
///
/// The refusal the open would give, or a directory, tree or log that cannot
/// be read.
pub fn check_store(config: &StorageConfig) -> StorageResult<()> {
    let dirs = durable_dirs(config);
    let resolved = canonical(&dirs)?;
    examine(config, &dirs, &resolved).map(|_| ())
}

/// Refuse to make a store in the empty directory `primary` while another
/// endpoint of `config`, volatile or not, keeps one: its format marker, which
/// only a primary has, or, in a store without a marker, the tree of its own
/// records. Two names are looked up on each endpoint; no tree is opened.
fn refuse_store_elsewhere(config: &StorageConfig, primary: &Path) -> StorageResult<()> {
    let records =
        crate::engine::scope::TreeId::system(crate::engine::partition::Partition::Deployment).dir();
    let holds = |path: PathBuf| path.try_exists().map_err(|e| io_at("look for", &path, e));
    for endpoint in &config.endpoints {
        let dir = endpoint.path.as_path();
        if dir == primary {
            continue;
        }
        let (holds, remedy) = if holds(dir.join(MARKER_FILE))? {
            (
                "the format marker",
                "Make that endpoint the first of the list that is not volatile again, with the \
                 durability it had, and open the store",
            )
        } else if holds(dir.join(&records))? {
            (
                "the records, without a format marker,",
                "Open it with the release and the endpoints that wrote it, or list the directory \
                 that kept its format marker first again",
            )
        } else {
            continue;
        };
        return Err(StorageError::PrimaryMoved {
            path: primary.display().to_string(),
            found: dir.display().to_string(),
            holds,
            remedy,
        });
    }
    Ok(())
}

/// Refuse `dir` when it keeps a tree at its top level: a partition's tree
/// or the directory of the columnar tables, which a store keeps under the
/// system set and its namespaces' sets. Only a store written before trees
/// had sets lays them out there, and nothing is changed in it.
///
/// # Errors
///
/// [`StorageError::UnsupportedLayout`] naming the first such tree; a
/// directory that cannot be listed.
fn refuse_flat_layout(dir: &Path) -> StorageResult<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io_at("list", dir, e)),
    };
    for entry in entries {
        let entry = entry.map_err(|e| io_at("list", dir, e))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let is_tree = name == crate::engine::scope::TABLES_DIR
            || crate::engine::partition::Partition::all()
                .iter()
                .any(|part| part.name() == name);
        if is_tree && entry.path().is_dir() {
            return Err(StorageError::UnsupportedLayout {
                path: dir.display().to_string(),
                tree: name.to_owned(),
            });
        }
    }
    Ok(())
}

/// [`prepare`] for the open a restore makes of the directories `claim`
/// holds: the holds pass from the claim to the engine, and the unfinished
/// restore the claim is for does not refuse it.
///
/// # Errors
///
/// [`StorageError::RestoreTarget`] when `config` names other directories
/// than the claim covers; a format refusal.
pub fn prepare_restoring(config: &StorageConfig, claim: RestoreClaim) -> StorageResult<Prepared> {
    if canonical(&durable_dirs(config))? != claim.claim.endpoints {
        return Err(StorageError::RestoreTarget {
            path: config.data_dir().display().to_string(),
            reason: "the configuration names other directories than the restore claimed".into(),
        });
    }
    Ok(Prepared {
        format: prepare_primary(config)?,
        locks: claim.locks,
        left_by_published: Vec::new(),
    })
}

/// The format half of [`prepare`], on the primary endpoint.
fn prepare_primary(config: &StorageConfig) -> StorageResult<FormatOpen> {
    let Some(&primary) = durable_dirs(config).first() else {
        return Ok(FormatOpen::Volatile);
    };
    prepare_dir(
        primary,
        coordinode_core::version::engine_format_version(),
        MIGRATIONS,
    )
}

/// The directories of the configuration's durable endpoints, in order: the
/// first is the primary's ([`StorageConfig::primary`]), and there is none
/// when every endpoint is volatile.
fn durable_dirs(config: &StorageConfig) -> Vec<&Path> {
    config
        .endpoints
        .iter()
        .filter(|endpoint| endpoint.durability != Durability::Volatile)
        .map(|endpoint| endpoint.path.as_path())
        .collect()
}

/// Take a restore's hold on `dir`, which exists: its lock file is created
/// only in an empty directory. A directory with content but no lock file
/// holds something no store or restore of this engine made: `Ok(None)`, and
/// nothing in it is changed.
///
/// # Errors
///
/// [`StorageError::StoreInUse`] when another holder has it.
fn hold_for_restore(dir: &Path) -> StorageResult<Option<std::fs::File>> {
    let path = dir.join(LOCK_FILE);
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if is_empty(dir)? {
        options.create(true).truncate(false);
    }
    match options.open(&path) {
        Ok(file) => hold(dir, file).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_at("open", &path, e)),
    }
}

/// Lock `file`, the lock file of `dir`, exclusively without waiting.
fn hold(dir: &Path, file: std::fs::File) -> StorageResult<std::fs::File> {
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => Err(StorageError::StoreInUse {
            path: dir.display().to_string(),
        }),
        Err(std::fs::TryLockError::Error(e)) => Err(io_at("lock", &dir.join(LOCK_FILE), e)),
    }
}

/// `dirs`, which exist, resolved: what a claim records them by. Two
/// endpoints resolving to one directory would hold each other's lock and
/// store their trees on top of each other, so they are refused.
fn canonical(dirs: &[&Path]) -> StorageResult<Vec<PathBuf>> {
    let resolved: Vec<PathBuf> = dirs
        .iter()
        .map(|dir| std::fs::canonicalize(dir).map_err(|e| io_at("resolve", dir, e)))
        .collect::<StorageResult<_>>()?;
    for (i, path) in resolved.iter().enumerate() {
        if resolved[..i].contains(path) {
            return Err(StorageError::InvalidConfig(format!(
                "two endpoints name the same directory {}",
                path.display()
            )));
        }
    }
    Ok(resolved)
}

/// [`prepare`] for one directory, a target format and a set of steps.
pub fn prepare_dir(dir: &Path, runs: u32, steps: &[MigrationStep]) -> StorageResult<FormatOpen> {
    let decision = decide_format(dir, parse_marker(dir)?, runs, steps)?;
    carry_out(dir, runs, decision)
}

/// The line of the format marker saying every record of the directory
/// carries its revision: what a directory this build writes, or one brought
/// to it, records beside its format.
pub const REVISIONS_LINE: &str = "record-revisions";

/// The marker's text, `None` without a marker.
fn marker_text(dir: &Path) -> StorageResult<Option<String>> {
    let path = dir.join(MARKER_FILE);
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_at("read", &path, e)),
    }
}

/// The line of the format marker saying the store holds temporal nodes only
/// in their timeline ([`MarkerLayout::Timeline`]).
pub const TIMELINE_LINE: &str = "temporal-timeline";

/// The line of the format marker saying what [`REVISIONS_LINE`] says and
/// that every declared `IMPLIES` is recorded under the label it implies
/// ([`MarkerLayout::TimelineAndImplications`]). It stands in place of that
/// line, which a release keeping no such records requires as it is: it would
/// change definitions without their records and leave the marker as it was,
/// so it refuses the store instead of opening it.
pub const IMPLICATIONS_LINE: &str = "record-revisions reverse-implications";

/// What names the layout of the log entries this build writes and applies, in
/// the calls the members of a group make to each other. Two builds may run
/// one engine format and host epoch and still not apply each other's entries:
/// one from before [`IMPLICATIONS_LINE`] defines a type without the records
/// this one requires, and one from before the rows of `STORAGE COLUMNAR`
/// tables were part of a commit cannot read them. Whatever changes what an
/// entry has to carry, or may, changes these bytes. A directory is judged by
/// its own marker and contents, never by them.
pub const ENTRY_LAYOUT: [u8; 4] = *b"ROW1";

/// What a directory's marker records, read once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Marker {
    /// The engine format it names.
    format: u32,
    /// Whether it carries [`REVISIONS_LINE`] or [`IMPLICATIONS_LINE`].
    revisions: bool,
    /// What [`TIMELINE_LINE`] and [`IMPLICATIONS_LINE`] record.
    layout: MarkerLayout,
}

/// The directory's marker, `None` without one.
fn parse_marker(dir: &Path) -> StorageResult<Option<Marker>> {
    let Some(text) = marker_text(dir)? else {
        return Ok(None);
    };
    let mut lines = text.lines();
    let format = lines
        .next()
        .unwrap_or_default()
        .trim()
        .parse()
        .map_err(|_| {
            StorageError::Io(format!(
                "{} does not name an engine format: {text:?}",
                dir.join(MARKER_FILE).display()
            ))
        })?;
    let (mut revisions, mut implications, mut timeline) = (false, false, false);
    for line in lines {
        match line {
            REVISIONS_LINE => revisions = true,
            IMPLICATIONS_LINE => implications = true,
            TIMELINE_LINE => timeline = true,
            _ => {}
        }
    }
    Ok(Some(Marker {
        format,
        revisions: revisions || implications,
        layout: match (timeline, implications) {
            (true, true) => MarkerLayout::TimelineAndImplications,
            (true, false) => MarkerLayout::Timeline,
            (false, _) => MarkerLayout::Unverified,
        },
    }))
}

/// The format a directory's marker names, `None` without a marker.
pub fn read_marker(dir: &Path) -> StorageResult<Option<u32>> {
    Ok(parse_marker(dir)?.map(|marker| marker.format))
}

/// Whether the directory's marker says its records carry their revisions
/// ([`REVISIONS_LINE`], [`IMPLICATIONS_LINE`]).
///
/// # Errors
///
/// The marker cannot be read.
pub fn marker_has_revisions(dir: &Path) -> StorageResult<bool> {
    Ok(parse_marker(dir)?.is_some_and(|marker| marker.revisions))
}

/// What the directory's marker records of the store's layout, `None` without
/// a marker.
///
/// # Errors
///
/// The marker cannot be read.
pub fn marker_layout(dir: &Path) -> StorageResult<Option<MarkerLayout>> {
    Ok(parse_marker(dir)?.map(|marker| marker.layout))
}

/// Record `format` as the directory's format, its records carrying their
/// revisions, and `layout` as what is established of its layout: written aside, made durable, then renamed over the marker, so a crash
/// leaves the old marker or the new one and never a torn one. The marker is
/// charged to `footprints` before it is written.
pub fn write_marker(
    dir: &Path,
    format: u32,
    layout: MarkerLayout,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    let text = marker_saying(format, layout);
    write_atomically(dir, MARKER_FILE, &text, footprints)
}

/// Record this process's format and `layout` in a directory nobody keeps
/// ([`StorageConfig::disposable_on`]): nothing is synced and nothing charged.
pub(crate) fn write_disposable_marker(dir: &Path, layout: MarkerLayout) -> StorageResult<()> {
    let format = coordinode_core::version::engine_format_version();
    let path = dir.join(MARKER_FILE);
    std::fs::write(&path, marker_saying(format, layout)).map_err(|e| io_at("write", &path, e))
}

/// The text of a marker of `format` and `layout`.
fn marker_saying(format: u32, layout: MarkerLayout) -> String {
    match layout {
        MarkerLayout::TimelineAndImplications => {
            format!("{format}\n{IMPLICATIONS_LINE}\n{TIMELINE_LINE}\n")
        }
        MarkerLayout::Timeline => format!("{format}\n{REVISIONS_LINE}\n{TIMELINE_LINE}\n"),
        MarkerLayout::Unverified => format!("{format}\n{REVISIONS_LINE}\n"),
    }
}

/// Name of the file each claimed endpoint directory holds while a restore
/// into it is unfinished.
pub const RESTORE_FILE: &str = "RESTORE_INCOMPLETE";

/// What a restore claims: the image it installs and every directory it
/// installs into, resolved, in configuration order.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Claim {
    image: u64,
    endpoints: Vec<PathBuf>,
}

impl Claim {
    fn encode(&self) -> String {
        let mut text = format!("{:016x}\n", self.image);
        for endpoint in &self.endpoints {
            text.push_str(&endpoint.to_string_lossy());
            text.push('\n');
        }
        text
    }

    fn decode(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let image = u64::from_str_radix(lines.next()?, 16).ok()?;
        Some(Self {
            image,
            endpoints: lines.map(PathBuf::from).collect(),
        })
    }
}

/// The claim of the unfinished restore into `dir`, `None` when none is.
fn read_claim(dir: &Path) -> StorageResult<Option<Claim>> {
    let path = dir.join(RESTORE_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_at("read", &path, e)),
    };
    Claim::decode(&text).map(Some).ok_or_else(|| {
        StorageError::Io(format!(
            "{} does not name a restore: {text:?}",
            path.display()
        ))
    })
}

/// A restore's ownership of its target directories, from the claim until it
/// is passed to the engine open that installs the image
/// ([`prepare_restoring`]).
#[derive(Debug)]
pub struct RestoreClaim {
    claim: Claim,
    locks: DirectoryLocks,
}

impl RestoreClaim {
    /// The checksum of the image the claim is for.
    #[must_use]
    pub fn image(&self) -> u64 {
        self.claim.image
    }
}

/// Claim the configured directories for the restore of the image with
/// checksum `image`, before anything is installed. Every durable endpoint
/// is held from before it is checked until the returned claim (or the
/// engine it is passed to) is dropped. Each must be empty, or the
/// unfinished restore of this same image into this same set of directories
/// is taken up again. From the claim until [`finish_restore`], only the open
/// the claim is passed to opens them, so a restore cut short is never
/// served half installed.
///
/// # Errors
///
/// [`StorageError::RestoreTarget`] when every endpoint is volatile, a
/// directory holds a store or something else, or the unfinished restore of
/// another image or into other directories; nothing is changed then.
/// [`StorageError::StoreInUse`] when an open or a restore holds one. A
/// write failure.
pub fn begin_restore(config: &StorageConfig, image: u64) -> StorageResult<RestoreClaim> {
    begin_restore_with(config, image, &mut || Ok(()))
}

/// [`begin_restore`], calling `step` once the target is checked and after
/// each write that claims it; an error from `step` ends the claim there, as
/// a crash at that point would.
pub(crate) fn begin_restore_with(
    config: &StorageConfig,
    image: u64,
    step: &mut dyn FnMut() -> StorageResult<()>,
) -> StorageResult<RestoreClaim> {
    let refuse = |path: &Path, reason: &str| StorageError::RestoreTarget {
        path: path.display().to_string(),
        reason: reason.into(),
    };
    // The primary holds the engine format and the claim that covers the
    // rest: a configuration that keeps nothing has no place for either.
    let dirs = durable_dirs(config);
    let Some(&primary) = dirs.first() else {
        return Err(match config.endpoints.first() {
            Some(first) => refuse(
                &first.path,
                "every endpoint is volatile; a restore installs into durable directories",
            ),
            None => refuse(Path::new(""), "no endpoint is configured"),
        });
    };
    // Content no store or restore of this engine made is refused before any
    // directory is created; the check under the holds below decides.
    for &dir in &dirs {
        if !is_empty(dir)? && !dir.join(LOCK_FILE).exists() {
            return Err(refuse(
                dir,
                "it is not empty; a restore installs only into empty directories",
            ));
        }
    }
    for &dir in &dirs {
        if !dir.exists() {
            std::fs::create_dir_all(dir).map_err(|e| io_at("create", dir, e))?;
        }
    }
    let resolved = canonical(&dirs)?;
    let mut locks = DirectoryLocks::default();
    for &dir in &dirs {
        match hold_for_restore(dir)? {
            Some(file) => locks.0.push(file),
            None => {
                return Err(refuse(
                    dir,
                    "it is not empty; a restore installs only into empty directories",
                ));
            }
        }
    }
    let ours = Claim {
        image,
        endpoints: resolved,
    };
    // The primary's claim is written last, so it standing means every
    // directory it names was claimed: those are taken up whatever their own
    // claim or content. Without it, each directory is empty or carries this
    // claim from a cut-short one.
    match read_claim(primary)? {
        Some(found) if found == ours => {}
        Some(found) => return Err(refuse(primary, &other_claim(&found, &ours))),
        None => {
            for &dir in &dirs {
                match read_claim(dir)? {
                    Some(found) if found == ours => {}
                    Some(found) => return Err(refuse(dir, &other_claim(&found, &ours))),
                    None if is_empty(dir)? => {}
                    None => {
                        return Err(refuse(
                            dir,
                            "it is not empty; a restore installs only into empty directories",
                        ));
                    }
                }
            }
        }
    }
    step()?;
    let none = crate::engine::footprint::Footprints::default();
    let encoded = ours.encode();
    // Secondaries first, the primary last, then the format the primary's
    // store is opened in.
    for &dir in dirs.iter().skip(1).chain(std::iter::once(&primary)) {
        if read_claim(dir)?.as_ref() != Some(&ours) {
            write_atomically(dir, RESTORE_FILE, &encoded, &none)?;
            step()?;
        }
    }
    if read_marker(primary)?.is_none() {
        // The image is not judged here: its first open reads its layout.
        write_marker(
            primary,
            coordinode_core::version::engine_format_version(),
            MarkerLayout::Unverified,
            &none,
        )?;
        step()?;
    }
    Ok(RestoreClaim { claim: ours, locks })
}

/// Why `found` keeps a restore claiming `ours` out.
fn other_claim(found: &Claim, ours: &Claim) -> String {
    if found.image == ours.image {
        "it holds an unfinished restore into another set of directories; run that one again, \
         or empty the directories"
            .into()
    } else {
        format!(
            "it holds the unfinished restore of image {:#018x}, not of {:#018x}; finish that \
             one, or empty the directories",
            found.image, ours.image
        )
    }
}

/// End the restore into `config`'s directories, once its image is installed
/// and durable, while the engine the claim was passed to still holds them:
/// from then on the store opens as usual. The primary's claim goes first:
/// a stop before it leaves a restore that is taken up again, a stop after it
/// a published store whose secondaries stay bound to it.
///
/// # Errors
///
/// A claim cannot be removed.
pub fn finish_restore(config: &StorageConfig) -> StorageResult<()> {
    finish_restore_with(config, &mut || Ok(()))
}

/// [`finish_restore`], calling `step` after each claim it removes; an error
/// from `step` ends it there, as a crash at that point would.
pub(crate) fn finish_restore_with(
    config: &StorageConfig,
    step: &mut dyn FnMut() -> StorageResult<()>,
) -> StorageResult<()> {
    let dirs = durable_dirs(config);
    // The primary's claim first: its removal is the one point the store is
    // published at. The secondaries' claims left after it still name their
    // whole set, so no other store takes one of them, and an open of this
    // configuration removes them.
    for &dir in dirs.first().into_iter().chain(dirs.iter().skip(1)) {
        remove_claim(dir)?;
        step()?;
    }
    Ok(())
}

/// Remove the claim in `dir`, durably; none there is nothing to do.
fn remove_claim(dir: &Path) -> StorageResult<()> {
    let path = dir.join(RESTORE_FILE);
    match std::fs::remove_file(&path) {
        Ok(()) => sync_dir(dir),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_at("remove", &path, e)),
    }
}

/// Write `text` to `name` in `dir`: written aside, made durable, then
/// renamed over the file, so a crash leaves the old content or the new and
/// never a torn one. Charged to `footprints` before it is written.
fn write_atomically(
    dir: &Path,
    name: &str,
    text: &str,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    use std::io::Write;
    let path = dir.join(name);
    let staged: PathBuf = dir.join(format!("{name}.tmp"));
    if let Some(charge) = footprints.file(&staged) {
        charge.charge_to(text.len() as u64)?;
    }
    let mut file = std::fs::File::create(&staged).map_err(|e| io_at("create", &staged, e))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| io_at("write", &staged, e))?;
    drop(file);
    std::fs::rename(&staged, &path).map_err(|e| io_at("rename", &path, e))?;
    // Within one directory: one endpoint, nothing to refuse.
    footprints
        .renamed(&staged, &path)
        .map_err(|e| io_at("charge", &path, e))?;
    sync_dir(dir)
}

/// Make a rename in `dir` durable. Windows has no directory handle to sync;
/// NTFS journals the rename itself.
fn sync_dir(dir: &Path) -> StorageResult<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)
            .and_then(|d| d.sync_all())
            .map_err(|e| io_at("sync", dir, e))?;
    }
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

/// Whether `dir` holds nothing but what taking it leaves: its lock file and
/// a claim written aside and never renamed in.
fn is_empty(dir: &Path) -> StorageResult<bool> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(e) => return Err(io_at("list", dir, e)),
    };
    let staged_claim = format!("{RESTORE_FILE}.tmp");
    for entry in entries {
        let name = entry.map_err(|e| io_at("list", dir, e))?.file_name();
        if name != LOCK_FILE && name.to_str() != Some(staged_claim.as_str()) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn io_at(what: &str, path: &Path, e: std::io::Error) -> StorageError {
    StorageError::Io(format!("{what} {}: {e}", path.display()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
