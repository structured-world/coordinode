//! Offline migration of a data directory to the format this build reads.
//!
//! The engine opens only its own format and refuses anything else without
//! touching it. A directory written by an earlier build is brought forward
//! here instead, with the server stopped: every [`Migration`] recognises the
//! old shape it handles from the bytes themselves, leaves current data alone,
//! and rewrites what it recognises. Code that reads a retired encoding lives
//! in this crate, never in the engine.
//!
//! A run only reports by default; [`apply`] changes files. Every file it
//! replaces is kept first as a hard link under `migrate-backup/<run>/` in the
//! data directory, so a run costs no space for the copy and can be undone by
//! moving the files back.

pub mod check;
pub mod journal_stats;
pub mod migrations;
pub mod node_sizes;
pub mod oplog;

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
    /// The backup of a run over `data` named `run`.
    pub fn new(data: &Path, run: &str) -> Self {
        Self {
            data: data.to_path_buf(),
            root: data.join(BACKUP_DIR).join(run),
        }
    }

    /// Keep `file` (inside the data directory) under the backup, at its path
    /// relative to the data directory: a hard link, or a copy where the
    /// filesystem has none.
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
        match std::fs::hard_link(file, &kept) {
            Ok(()) => {}
            // Kept by an earlier pass of this run: that copy holds the
            // original, and writing onto the name could truncate `file`
            // itself through the shared link.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            // No links on this filesystem: a copy, into a new file only.
            Err(_) => {
                let mut source = std::fs::File::open(file)
                    .with_context(|| format!("open {}", file.display()))?;
                let mut target = std::fs::File::create_new(&kept)
                    .with_context(|| format!("create {}", kept.display()))?;
                std::io::copy(&mut source, &mut target)
                    .with_context(|| format!("keep {} as {}", file.display(), kept.display()))?;
            }
        }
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
/// A directory cannot be listed.
pub fn stores(data: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut stores = Vec::new();
    find_stores(data, &data.join(BACKUP_DIR), &mut stores)?;
    stores.sort();
    Ok(stores)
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
/// Nothing in `data` is changed, created or renamed.
///
/// # Errors
///
/// A migration cannot read what it surveys.
pub fn survey(data: &Path) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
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
    let backup = Backup::new(data, run);
    let found = survey(data)?;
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
