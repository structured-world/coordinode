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

/// The check every run makes first, the engine's own: a store of another
/// engine format, or one holding temporal nodes in the layout releases
/// before 0.14 wrote, is refused, as opening it refuses it. It reads the
/// store and changes nothing, so it runs on the data directory itself.
pub static STORE_FORMAT: Migration = Migration {
    name: "store-format",
    summary: "refuse a store of another engine format or holding temporal nodes outside \
              their timeline",
    effect: Effect::Refuses,
    survey: survey_store_format,
    apply: refuse_store_format,
};

/// [`STORE_FORMAT`]'s findings: every store under `data` of another engine
/// format, and every one of this format whose marker does not record its
/// temporal layout and that holds a row of the earlier one.
fn survey_store_format(data: &Path) -> anyhow::Result<Vec<Finding>> {
    use anyhow::Context as _;
    use coordinode_storage::format::{MarkerLayout, marker_layout, read_marker, timeline};
    let runs = coordinode_core::version::engine_format_version();
    let mut findings = Vec::new();
    for dir in stores(data)? {
        let found = read_marker(&dir)?;
        if found != Some(runs) {
            findings.push(Finding {
                path: dir,
                detail: format!(
                    "engine format {}; this build opens only engine format {runs}",
                    found.map_or_else(|| "unknown".to_owned(), |f| f.to_string())
                ),
            });
            continue;
        }
        // Recorded by the open that read it, or true of a store this build
        // made: nothing to read again.
        if marker_layout(&dir)? == Some(MarkerLayout::Timeline) {
            continue;
        }
        let config = coordinode_storage::engine::config::StorageConfig::single_directory(&dir);
        if let Some(found) = timeline::find_pre_timeline_row(&config)
            .with_context(|| format!("read the store {}", dir.display()))?
        {
            findings.push(Finding {
                path: dir,
                detail: format!("{} in {}", found.row, found.place),
            });
        }
    }
    Ok(findings)
}

/// A refusal is never applied: [`apply`] ends before it changes anything.
fn refuse_store_format(finding: &Finding, _: &Backup) -> anyhow::Result<()> {
    anyhow::bail!(
        "{}: {}; this build does not bring that store forward",
        finding.path.display(),
        finding.detail
    )
}

/// Everything every migration finds in `data`, in migration order, up to
/// and including the first that refuses the directory: what the ones after
/// it would rewrite is then beside the point, and they are not asked.
/// [`STORE_FORMAT`] comes first. Nothing in `data` is changed: the release
/// steps open the stores in a working copy under the backup directory, which
/// is removed again, and a build without steps makes none.
///
/// # Errors
///
/// `data` is refused, cannot be read or copied, or a migration cannot read
/// what it surveys.
pub fn survey(data: &Path) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
    refuse_unmarked(data)?;
    let format = (STORE_FORMAT.survey)(data)?;
    let refused = !format.is_empty();
    let mut found = vec![(&STORE_FORMAT, format)];
    if refused || migrations().next().is_none() {
        return Ok(found);
    }
    let copy = report::ReportCopy::new(data)?;
    found.extend(
        survey_in(copy.path())?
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
            }),
    );
    Ok(found)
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
/// the backup named `run`. Returns what was found: when a finding refuses
/// the directory, or nothing is left to rewrite, that and nothing else, no
/// backup made and nothing changed.
///
/// # Errors
///
/// The survey fails, or the backup cannot be made; then nothing was
/// changed. Otherwise the first finding that cannot be rewritten; the ones
/// before it are done and kept in the backup, the ones after it are
/// untouched.
pub fn apply(data: &Path, run: &str) -> anyhow::Result<Vec<(&'static Migration, Vec<Finding>)>> {
    // Found without opening `data`: each store is kept before it is opened.
    let found = survey(data)?;
    if refusals(&found).next().is_some() || found.iter().all(|(_, findings)| findings.is_empty()) {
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
