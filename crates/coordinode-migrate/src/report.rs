//! The working copy a report opens in place of the data directory: opening a
//! store rewrites its trees' manifests, and a report changes nothing.
//!
//! The copy lives under the backup directory, on the data directory's own
//! filesystem. Table and blob files, which no open rewrites, are hard links;
//! every other file is copied, since an open may write it in place.

use std::path::{Path, PathBuf};

use anyhow::Context as _;

/// Directories whose files a tree never changes once written.
const IMMUTABLE_DIRS: &[&str] = &["tables", "blobs"];

/// Whether the file at `relative` (to a data directory) is never rewritten
/// once written: a table or blob file. Any other may be written in place.
pub(crate) fn immutable(relative: &Path) -> bool {
    relative.parent().is_some_and(|dir| {
        dir.components()
            .any(|part| IMMUTABLE_DIRS.iter().any(|name| part.as_os_str() == *name))
    })
}

/// A working copy of a data directory, removed when dropped.
pub(crate) struct ReportCopy {
    data: PathBuf,
    root: PathBuf,
    /// The backup directory did not exist before the copy made it.
    made_backup_dir: bool,
}

impl ReportCopy {
    /// Copy `data` into a new directory under its backup directory.
    ///
    /// # Errors
    ///
    /// A file cannot be listed, linked or copied.
    pub(crate) fn new(data: &Path) -> anyhow::Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        Self::named(data, &format!("report-{}-{nanos}", std::process::id()))
    }

    /// [`Self::new`] into the directory `name` under the backup directory.
    pub(crate) fn named(data: &Path, name: &str) -> anyhow::Result<Self> {
        let backup = data.join(crate::BACKUP_DIR);
        let made_backup_dir = !backup.exists();
        let root = backup.join(name);
        std::fs::create_dir_all(&backup).with_context(|| format!("create {}", backup.display()))?;
        // Created here, exclusively: only a directory this report made is
        // its to remove.
        std::fs::create_dir(&root).with_context(|| format!("create {}", root.display()))?;
        let copy = Self {
            data: data.to_path_buf(),
            root,
            made_backup_dir,
        };
        copy_dir(data, &copy.root, &backup, false)?;
        Ok(copy)
    }

    /// The copy's data directory.
    pub(crate) fn path(&self) -> &Path {
        &self.root
    }

    /// `path` inside the copy, named as it is in the data directory.
    pub(crate) fn original(&self, path: &Path) -> PathBuf {
        path.strip_prefix(&self.root)
            .map_or_else(|_| path.to_path_buf(), |relative| self.data.join(relative))
    }
}

impl Drop for ReportCopy {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.root) {
            eprintln!(
                "could not remove the report copy {}: {e}",
                self.root.display()
            );
        }
        let backup = self.data.join(crate::BACKUP_DIR);
        // Left when something else was put there meanwhile.
        if self.made_backup_dir
            && let Err(e) = std::fs::remove_dir(&backup)
            && e.kind() != std::io::ErrorKind::DirectoryNotEmpty
        {
            eprintln!("could not remove {}: {e}", backup.display());
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

/// Copy the entries of `from` into `to`, leaving out `skip`; `immutable` once
/// inside a directory whose files are never rewritten.
fn copy_dir(from: &Path, to: &Path, skip: &Path, immutable: bool) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(from).with_context(|| format!("list {}", from.display()))? {
        let entry = entry.with_context(|| format!("list {}", from.display()))?;
        let path = entry.path();
        if path == skip {
            continue;
        }
        let target = to.join(entry.file_name());
        let kind = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?;
        if kind.is_dir() {
            std::fs::create_dir(&target).with_context(|| format!("create {}", target.display()))?;
            let inner = immutable
                || IMMUTABLE_DIRS
                    .iter()
                    .any(|name| entry.file_name() == std::ffi::OsStr::new(name));
            copy_dir(&path, &target, skip, inner)?;
        } else if kind.is_file() {
            let linked = immutable && std::fs::hard_link(&path, &target).is_ok();
            if !linked {
                std::fs::copy(&path, &target)
                    .with_context(|| format!("copy {} to {}", path.display(), target.display()))?;
            }
        }
    }
    Ok(())
}
