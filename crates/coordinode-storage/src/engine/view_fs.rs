//! A file system that reads the files of the host as they stand and keeps
//! every change to itself.
//!
//! Opening a tree is not a read: recovery rolls the manifest over, takes
//! the directory lock and may drop what it finds orphaned. A caller that
//! only inspects a tree, before anyone has decided to change it, opens it
//! through this view instead. Reads reach the host's files; a file opened
//! for writing is first copied into memory, a file made, renamed or removed
//! is made, renamed or removed in the view alone. When the view is dropped
//! the host holds exactly the files, names and bytes it held before.
//!
//! The copy is taken of what a tree rewrites when it opens: its manifest
//! and its lock. Tables are read where they are.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use lsm_tree::fs::{Fs, FsDirEntry, FsFile, FsMetadata, FsOpenOptions, MemFs, StdFs};
use lsm_tree::io;

/// Where a name of the view leads.
enum Place {
    /// To a file or directory made in the view.
    View,
    /// To this file or directory of the host.
    Host(PathBuf),
    /// Nowhere.
    Absent,
}

/// What the view has done to names of the host.
#[derive(Default)]
struct Marks {
    /// Names removed or renamed away, and with a directory everything
    /// under it.
    gone: HashSet<PathBuf>,
    /// Names given to files of the host by a rename or a link.
    moved: HashMap<PathBuf, PathBuf>,
}

impl Marks {
    fn hidden(&self, path: &Path) -> bool {
        path.ancestors().any(|above| self.gone.contains(above))
    }
}

/// The host's files, read as they stand; every change kept in memory.
pub(crate) struct ViewFs {
    host: std::sync::Arc<dyn Fs>,
    view: MemFs,
    // parking_lot: uncontended path never enters the kernel.
    marks: parking_lot::Mutex<Marks>,
}

impl std::fmt::Debug for ViewFs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewFs").finish_non_exhaustive()
    }
}

fn not_found(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("not found: {}", path.display()),
    )
}

fn already_exists(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("already exists: {}", path.display()),
    )
}

impl ViewFs {
    /// A view of the operating system's files that has changed nothing yet.
    pub(crate) fn new() -> Self {
        Self::over(std::sync::Arc::new(StdFs))
    }

    /// A view of the files `host` holds that has changed nothing yet: the
    /// filesystem a store's trees actually live on, which need not be the
    /// operating system's.
    pub(crate) fn over(host: std::sync::Arc<dyn Fs>) -> Self {
        Self {
            host,
            view: MemFs::new(),
            marks: parking_lot::Mutex::new(Marks::default()),
        }
    }

    fn place_in(&self, marks: &Marks, path: &Path) -> io::Result<Place> {
        if self.view.exists(path)? {
            return Ok(Place::View);
        }
        if let Some(host) = marks.moved.get(path) {
            return Ok(Place::Host(host.clone()));
        }
        if !marks.hidden(path) && self.host.exists(path)? {
            return Ok(Place::Host(path.to_path_buf()));
        }
        Ok(Place::Absent)
    }

    /// Make the directories above `path` in the view, when the view shows
    /// them at all.
    fn parent_in_view(&self, marks: &Marks, path: &Path) -> io::Result<()> {
        let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
            return Ok(());
        };
        match self.place_in(marks, parent)? {
            Place::Absent => Err(not_found(parent)),
            Place::View | Place::Host(_) => self.view.create_dir_all(parent),
        }
    }

    /// Put the bytes of the host's file `host` under `path` in the view.
    fn copy_up(&self, host: &Path, path: &Path) -> io::Result<()> {
        let from = self.host.open(host, &FsOpenOptions::new().read(true))?;
        let len = usize::try_from(from.metadata()?.len)
            .map_err(|_| io::Error::other("a file too large to copy into the view"))?;
        let mut bytes = vec![0; len];
        let read = from.read_at(&mut bytes, 0)?;
        bytes.truncate(read);
        let mut to = self.view.open(
            path,
            &FsOpenOptions::new().write(true).create(true).truncate(true),
        )?;
        std::io::Write::write_all(&mut to, &bytes).map_err(io::Error::from)
    }
}

impl Fs for ViewFs {
    fn open(&self, path: &Path, opts: &FsOpenOptions) -> io::Result<Box<dyn FsFile>> {
        let writes = opts.write || opts.append || opts.create || opts.create_new || opts.truncate;
        let mut marks = self.marks.lock();
        match self.place_in(&marks, path)? {
            Place::View => self.view.open(path, opts),
            Place::Host(host) if !writes => self.host.open(&host, opts),
            Place::Host(_) if opts.create_new => Err(already_exists(path)),
            Place::Host(host) => {
                self.parent_in_view(&marks, path)?;
                self.copy_up(&host, path)?;
                marks.moved.remove(path);
                self.view.open(path, opts)
            }
            Place::Absent if !writes => Err(not_found(path)),
            Place::Absent => {
                self.parent_in_view(&marks, path)?;
                self.view.open(path, opts)
            }
        }
    }

    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.view.create_dir_all(path)
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        let marks = self.marks.lock();
        match self.place_in(&marks, path)? {
            Place::Absent => {
                self.parent_in_view(&marks, path)?;
                self.view.create_dir_all(path)
            }
            Place::View | Place::Host(_) => Err(already_exists(path)),
        }
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<FsDirEntry>> {
        let marks = self.marks.lock();
        let mut entries: HashMap<String, FsDirEntry> = HashMap::new();
        let in_view = self.view.exists(path)?;
        let on_host = !marks.hidden(path) && self.host.exists(path)?;
        if !in_view && !on_host {
            return Err(not_found(path));
        }
        if on_host {
            for entry in self.host.read_dir(path)? {
                if !marks.gone.contains(&entry.path) {
                    entries.insert(entry.file_name.clone(), entry);
                }
            }
        }
        for name in marks.moved.keys().filter(|to| to.parent() == Some(path)) {
            if let Some(file_name) = name.file_name().and_then(|n| n.to_str()) {
                entries.insert(
                    file_name.to_owned(),
                    FsDirEntry {
                        path: name.clone(),
                        file_name: file_name.to_owned(),
                        is_dir: false,
                    },
                );
            }
        }
        if in_view {
            for entry in self.view.read_dir(path)? {
                entries.insert(entry.file_name.clone(), entry);
            }
        }
        Ok(entries.into_values().collect())
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        let mut marks = self.marks.lock();
        match self.place_in(&marks, path)? {
            Place::View => self.view.remove_file(path)?,
            Place::Host(_) => {}
            Place::Absent => return Err(not_found(path)),
        }
        marks.moved.remove(path);
        marks.gone.insert(path.to_path_buf());
        Ok(())
    }

    fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let mut marks = self.marks.lock();
        match self.place_in(&marks, path)? {
            Place::View => self.view.remove_dir_all(path)?,
            Place::Host(_) => {}
            Place::Absent => return Err(not_found(path)),
        }
        marks.moved.retain(|to, _| !to.starts_with(path));
        marks.gone.insert(path.to_path_buf());
        Ok(())
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut marks = self.marks.lock();
        match self.place_in(&marks, from)? {
            Place::View => {
                self.parent_in_view(&marks, to)?;
                self.view.rename(from, to)?;
                marks.moved.remove(to);
            }
            // A file of the host takes its new name where it lies: nothing
            // of it is copied.
            Place::Host(host) => {
                if self.view.exists(to)? {
                    self.view.remove_file(to)?;
                }
                marks.moved.remove(from);
                marks.moved.insert(to.to_path_buf(), host);
            }
            Place::Absent => return Err(not_found(from)),
        }
        marks.gone.insert(from.to_path_buf());
        Ok(())
    }

    fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let marks = self.marks.lock();
        match self.place_in(&marks, path)? {
            Place::View => self.view.metadata(path),
            Place::Host(host) => self.host.metadata(&host),
            Place::Absent => Err(not_found(path)),
        }
    }

    // Nothing of the view is on a medium to sync.
    fn sync_directory(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }

    fn exists(&self, path: &Path) -> io::Result<bool> {
        let marks = self.marks.lock();
        Ok(!matches!(self.place_in(&marks, path)?, Place::Absent))
    }

    fn hard_link(&self, src: &Path, dst: &Path) -> io::Result<()> {
        let mut marks = self.marks.lock();
        if !matches!(self.place_in(&marks, dst)?, Place::Absent) {
            return Err(already_exists(dst));
        }
        match self.place_in(&marks, src)? {
            Place::View => {
                self.parent_in_view(&marks, dst)?;
                self.view.hard_link(src, dst)
            }
            Place::Host(host) => {
                marks.moved.insert(dst.to_path_buf(), host);
                Ok(())
            }
            Place::Absent => Err(not_found(src)),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
