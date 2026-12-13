//! Offline migration of a data directory to the format this build reads.
//!
//! The engine opens only its own format and refuses anything else without
//! touching it. A directory written by an earlier build is brought forward
//! here instead, with the server stopped: every [`Migration`] recognises the
//! old shape it handles from the bytes themselves, leaves current data alone,
//! and rewrites what it recognises. Code that reads a retired encoding lives
//! in this crate, never in the engine.
//!
//! A run only reports by default; [`apply`] changes files. Before it opens a
//! store, every file of it is kept under `migrate-backup/<run>/` in the data
//! directory, a directory each run creates for itself: table and blob files,
//! which nothing rewrites, as hard links (a copy where the filesystem has
//! none), and every other file as a copy, since the engine writes those in
//! place. The run can be undone by moving the kept files back.

pub mod check;
pub mod journal_stats;
pub mod migrations;
pub mod node_sizes;
pub mod oplog;
mod report;

use std::path::{Path, PathBuf};

pub use migrations::{RELEASE_STEPS, ReleaseStep, migrations};

/// Directory, inside the data directory, that keeps the replaced files.
pub const BACKUP_DIR: &str = "migrate-backup";

/// One migration: what it recognises and how it rewrites it.
pub struct Migration {
    /// Stable name, shown in reports.
    pub name: &'static str,
    /// What the migration changes, one line.
    pub summary: &'static str,
    /// What it does with what it finds.
    pub effect: Effect,
    /// Find what in the data directory needs this migration.
    pub survey: fn(&Path) -> anyhow::Result<Vec<Finding>>,
    /// Rewrite one finding, keeping what it replaces under `backup`.
    pub apply: fn(&Finding, &Backup) -> anyhow::Result<()>,
}

/// What a migration does with its findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// It rewrites each.
    Rewrites,
    /// It refuses the data directory for each: this build does not bring
    /// such a directory forward, and nothing of it is changed.
    Refuses,
}

/// One file a migration would rewrite, or refuses the directory for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// The file.
    pub path: PathBuf,
    /// What was found in it.
    pub detail: String,
}

/// Where a run keeps the files it replaces.
#[derive(Debug, Clone)]
pub struct Backup {
    data: PathBuf,
    root: PathBuf,
}

impl Backup {
    /// Where the backup of a run over `data` named `run` lives.
    fn at(data: &Path, run: &str) -> Self {
        Self {
            data: data.to_path_buf(),
            root: data.join(BACKUP_DIR).join(run),
        }
    }

    /// The backup of a new run over `data` named `run`, its directory
    /// created here and by this attempt alone: a directory of that name
    /// left by an earlier attempt, whose copies may have been cut short, is
    /// refused rather than taken for a whole backup.
    ///
    /// # Errors
    ///
    /// The directory exists already or cannot be created.
    pub fn create(data: &Path, run: &str) -> anyhow::Result<Self> {
        use anyhow::Context as _;
        let backup = Self::at(data, run);
        let parent = data.join(BACKUP_DIR);
        std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
        match std::fs::create_dir(&backup.root) {
            Ok(()) => Ok(backup),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(anyhow::anyhow!(
                "the backup {} exists: a run of that name was started before; run again \
                 under another name",
                backup.root.display()
            )),
            Err(e) => Err(e).with_context(|| format!("create {}", backup.root.display())),
        }
    }

    /// Keep `file` (inside the data directory) under the backup, at its path
    /// relative to the data directory: a table or blob file, which nothing
    /// rewrites, as a hard link where the filesystem has them; any other
    /// file as a copy, since the engine may append to it in place.
    ///
    /// # Errors
    ///
    /// `file` is outside the data directory, or the link and the copy fail.
    pub fn keep(&self, file: &Path) -> anyhow::Result<PathBuf> {
        use anyhow::Context as _;
        let relative = file
            .strip_prefix(&self.data)
            .with_context(|| format!("{} is outside {}", file.display(), self.data.display()))?;
        let kept = self.root.join(relative);
        if let Some(parent) = kept.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        if report::immutable(relative) {
            match std::fs::hard_link(file, &kept) {
                Ok(()) => return Ok(kept),
                // Kept by an earlier pass of this run: that one holds the
                // original.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(kept),
                // No links on this filesystem: a copy.
                Err(_) => {}
            }
        }
        // A copy, into a new file only: one kept by an earlier pass of this
        // run holds the original.
        let mut target = match std::fs::File::create_new(&kept) {
            Ok(target) => target,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(kept),
            Err(e) => return Err(e).with_context(|| format!("create {}", kept.display())),
        };
        let mut source =
            std::fs::File::open(file).with_context(|| format!("open {}", file.display()))?;
        std::io::copy(&mut source, &mut target)
            .with_context(|| format!("keep {} as {}", file.display(), kept.display()))?;
        target
            .sync_all()
            .with_context(|| format!("sync {}", kept.display()))?;
        Ok(kept)
    }
}

/// Every store under `data`, `data` itself included: each directory that
/// carries an engine format marker, wherever the server keeps it (the data
/// directory, its checkpoints, the capture a Raft snapshot is served from).
/// A directory without one is never opened, since opening it would create a
/// store there; the backup of earlier runs is not searched.
///
/// # Errors
///
/// A directory cannot be listed, or `data` holds a store without a marker.
pub fn stores(data: &Path) -> anyhow::Result<Vec<PathBuf>> {
    refuse_unmarked(data)?;
    let mut stores = Vec::new();
    find_stores(data, &data.join(BACKUP_DIR), &mut stores)?;
    stores.sort();
    Ok(stores)
}

/// Refuse `data` when it holds anything but a backup and no engine format
/// marker: the store of a release before the first carried forward (0.11),
/// which wrote none.
fn refuse_unmarked(data: &Path) -> anyhow::Result<()> {
    use anyhow::Context as _;
    if data.join(coordinode_storage::format::MARKER_FILE).is_file() {
        return Ok(());
    }
    let mut entries =
        std::fs::read_dir(data).with_context(|| format!("list {}", data.display()))?;
    let holds_data = entries.try_fold(false, |found, entry| {
        let entry = entry.with_context(|| format!("list {}", data.display()))?;
        anyhow::Ok(found || entry.file_name() != std::ffi::OsStr::new(BACKUP_DIR))
    })?;
    anyhow::ensure!(
        !holds_data,
        "{} holds a store without an engine format marker, written by a release before \
         0.11: this build does not bring it forward, and nothing of it was changed",
        data.display()
    );
    Ok(())
}

fn find_stores(dir: &Path, backup: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    use anyhow::Context as _;
    if dir.join(coordinode_storage::format::MARKER_FILE).is_file() {
        out.push(dir.to_path_buf());
    }
    for entry in std::fs::read_dir(dir).with_context(|| format!("list {}", dir.display()))? {
        let entry = entry.with_context(|| format!("list {}", dir.display()))?;
        let path = entry.path();
        let is_dir = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?
            .is_dir();
        if is_dir && path != backup {
            find_stores(&path, backup, out)?;
        }
    }
    Ok(())
}

/// Open the store at `dir` as a plain engine: no journal is replayed and
/// nothing of the server runs.
///
/// # Errors
///
/// The engine refuses the directory.
pub fn open_store(dir: &Path) -> anyhow::Result<coordinode_storage::engine::core::StorageEngine> {
    use anyhow::Context as _;
    coordinode_storage::engine::core::StorageEngine::open_checkpoint(dir)
        .with_context(|| format!("open the store {}", dir.display()))
}

/// Everything every migration finds in `data`, in migration order, up to
/// and including the first that refuses the directory: what the ones after
/// it would rewrite is then beside the point, and they are not asked.
/// Nothing in `data` is changed: the stores are opened in a working copy
/// under the backup directory, which is removed again.
///
/// # Errors
///
/// `data` is refused, cannot be copied, or a migration cannot read what it
/// surveys.
pub fn survey(data: &Path) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
    refuse_unmarked(data)?;
    let copy = report::ReportCopy::new(data)?;
    let found = survey_in(copy.path())?;
    Ok(found
        .into_iter()
        .map(|(migration, findings)| {
            let findings = findings
                .into_iter()
                .map(|finding| Finding {
                    path: copy.original(&finding.path),
                    detail: finding.detail,
                })
                .collect();
            (migration, findings)
        })
        .collect())
}

/// [`survey`] of the stores in `data` themselves, which opening them changes.
fn survey_in(data: &Path) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
    let mut found = Vec::new();
    for migration in migrations() {
        let findings = (migration.survey)(data)?;
        let refused = migration.effect == Effect::Refuses && !findings.is_empty();
        found.push((migration, findings));
        if refused {
            break;
        }
    }
    Ok(found)
}

/// The findings in `found` that refuse the directory.
pub fn refusals<'f>(
    found: &'f [(&'static Migration, Vec<Finding>)],
) -> impl Iterator<Item = &'f Finding> {
    found
        .iter()
        .filter(|(migration, _)| migration.effect == Effect::Refuses)
        .flat_map(|(_, findings)| findings)
}

/// Survey `data` and rewrite every finding, keeping what is replaced under
/// the backup named `run`. Returns what was rewritten.
///
/// # Errors
///
/// A finding refuses the directory: nothing was changed. Otherwise the first
/// finding that cannot be rewritten; the ones before it are done and kept in
/// the backup, the ones after it are untouched.
pub fn apply(data: &Path, run: &str) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
    // Found without opening `data`: each store is kept before it is opened.
    let found = survey(data)?;
    if found.iter().all(|(_, findings)| findings.is_empty()) {
        return Ok(found);
    }
    let backup = Backup::create(data, run)?;
    for (migration, findings) in &found {
        for finding in findings {
            (migration.apply)(finding, &backup)?;
        }
    }
    Ok(found)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod test_support;
#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
