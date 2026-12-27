//! A Tantivy directory for an index that is rebuilt rather than recovered.
//!
//! An index the engine derives from its own store and rebuilds from it every
//! time the index is opened gains nothing from durable files: a crash loses
//! nothing the rebuild does not restore. [`ScratchDirectory`] therefore writes
//! files without syncing them, so a commit costs no device flush, which on a
//! loaded host made one commit take a second and held every search waiting
//! for the index behind it. Reads go through the memory-mapped directory as
//! usual; written pages are in the page cache either way.
//!
//! Its files are charged to the owned footprint of the endpoint holding them
//! before they grow: an index build that does not fit stops with
//! [`io::ErrorKind::StorageFull`] instead of passing the endpoint's limit.
//! A file removed while a search still reads it keeps its blocks until the
//! last mapping of it goes, and stays charged until then.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_storage::engine::footprint::{
    FileCharge, Footprints, allocated_at, allocated_bytes,
};
use owning_ref::BoxRef;
use parking_lot::Mutex;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    AntiCallToken, Directory, DirectoryLock, FileHandle, Lock, MmapDirectory, OwnedBytes,
    TerminatingWrite, WatchCallback, WatchHandle, WritePtr,
};

/// A memory-mapped directory whose writes are never synced. Only for an
/// index rebuilt from its source whenever it is opened.
#[derive(Clone, Debug)]
pub struct ScratchDirectory {
    /// Everything but mapping files.
    inner: MmapDirectory,
    root: PathBuf,
    footprints: Footprints,
    /// Held while a name comes to mean another file, on disk and in the
    /// account, and while a file is mapped and its charge looked up: a
    /// mapping is joined to the charge of the file it maps, not of one that
    /// took the name in between.
    names: Arc<Mutex<Names>>,
}

/// The files mapped under the names they were opened by.
#[derive(Debug, Default)]
struct Names {
    /// Finds the live mapping of a name instead of making a second one. It
    /// goes by the name alone and forgets one only once its mapping is gone,
    /// so it is given up when a file that is still mapped loses its name, and
    /// opened again for the next file read.
    maps: Option<MmapDirectory>,
}

impl Names {
    /// The file at `path` under `root`, mapped.
    fn map(&mut self, root: &Path, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        let maps = match &self.maps {
            Some(maps) => maps,
            None => {
                let opened = MmapDirectory::open(root).map_err(|e| {
                    OpenReadError::wrap_io_error(io::Error::other(e), path.to_path_buf())
                })?;
                self.maps.insert(opened)
            }
        };
        maps.get_file_handle(path)
    }

    /// The file at `path` was removed: the name must open nothing, not the
    /// removed file a search may still map. Asked for it now, the cache can
    /// answer only from a live mapping; otherwise it forgets the name.
    fn removed(&mut self, path: &Path) {
        if self
            .maps
            .as_ref()
            .is_some_and(|maps| maps.get_file_handle(path).is_ok())
        {
            self.maps = None;
        }
    }
}

/// A mapped file with its charge. The fields drop in this order: the bytes
/// are given back after this mapping is gone.
struct Mapped {
    bytes: OwnedBytes,
    _charge: Arc<FileCharge>,
}

/// `bytes`, a mapping of the file charged as `charge`, keeping the charge as
/// long as any slice of them.
fn charged_mapping(bytes: OwnedBytes, charge: Arc<FileCharge>) -> OwnedBytes {
    let mapped = Box::new(Mapped {
        bytes,
        _charge: charge,
    });
    OwnedBytes::new(BoxRef::new(mapped).map(|mapped| mapped.bytes.as_slice()))
}

impl ScratchDirectory {
    /// A scratch directory at `root`, which must exist, its files charged to
    /// `footprints`.
    ///
    /// # Errors
    ///
    /// `root` cannot be opened as a directory.
    pub fn open(
        root: &Path,
        footprints: Footprints,
    ) -> Result<Self, tantivy::directory::error::OpenDirectoryError> {
        Ok(Self {
            inner: MmapDirectory::open(root)?,
            root: root.to_path_buf(),
            footprints,
            names: Arc::default(),
        })
    }
}

/// A file writer that flushes to the page cache and never to the device,
/// charging what it writes, and what the file system may allocate ahead of
/// it, before it writes it; the charge comes down to what the file system
/// allocated once the file is complete.
struct UnsyncedWriter {
    file: File,
    path: PathBuf,
    charge: Option<Arc<FileCharge>>,
    len: u64,
}

impl UnsyncedWriter {
    fn settle(&self) {
        if let Some(charge) = &self.charge
            && let Some(allocated) = allocated_at(&self.path)
        {
            charge.settle(allocated);
        }
    }
}

impl Write for UnsyncedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(charge) = &self.charge {
            // A file's length fits u64.
            charge.grow_appending(self.len + buf.len() as u64)?;
        }
        let n = self.file.write(buf)?;
        self.len += n as u64;
        if let Some(charge) = &self.charge
            && let Some(allocated) = allocated_at(&self.path)
        {
            charge.observe(allocated);
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TerminatingWrite for UnsyncedWriter {
    fn terminate_ref(&mut self, _: AntiCallToken) -> io::Result<()> {
        self.file.flush()?;
        self.settle();
        Ok(())
    }
}

impl Drop for UnsyncedWriter {
    fn drop(&mut self) {
        self.settle();
    }
}

impl Directory for ScratchDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        let mut names = self.names.lock();
        let handle = names.map(&self.root, path)?;
        let Some(charge) = self.footprints.file(&self.root.join(path)) else {
            // No limit to hold the file to.
            return Ok(handle);
        };
        let bytes = handle
            .read_bytes(0..handle.len())
            .map_err(|e| OpenReadError::wrap_io_error(e, path.to_path_buf()))?;
        Ok(Arc::new(charged_mapping(bytes, charge)))
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        let mut names = self.names.lock();
        self.inner.delete(path)?;
        names.removed(path);
        self.footprints.removed(&self.root.join(path));
        Ok(())
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        self.inner.exists(path)
    }

    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        let full = self.root.join(path);
        let _named = self.names.lock();
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&full)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::AlreadyExists {
                    OpenWriteError::FileAlreadyExists(path.to_path_buf())
                } else {
                    OpenWriteError::wrap_io_error(e, path.to_path_buf())
                }
            })?;
        // A name created anew holds nothing, whatever a removed file under
        // it was charged.
        self.footprints.removed(&full);
        Ok(BufWriter::new(Box::new(UnsyncedWriter {
            file,
            charge: self.footprints.file(&full),
            path: full,
            len: 0,
        })))
    }

    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        self.inner.atomic_read(path)
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        // A reader never sees a partly written file: the content goes to a
        // sibling first and replaces the target by rename. One writer per
        // index, so one fixed sibling name suffices.
        let target = self.root.join(path);
        let mut staged = target.clone().into_os_string();
        staged.push(".staged");
        let staged = PathBuf::from(staged);
        // What a failed earlier write left there takes its room until this one
        // replaces it: its charge stays through a refusal and is grown only
        // by what this write needs past it.
        let charge = self.footprints.file(&staged);
        if let Some(charge) = &charge {
            charge.grow_appending(data.len() as u64)?;
        }
        let written = std::fs::write(&staged, data);
        if let Some(charge) = &charge {
            match std::fs::metadata(&staged) {
                Ok(meta) => charge.settle(allocated_bytes(&meta)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => self.footprints.removed(&staged),
                // Its size cannot be read: the charge made ahead stands.
                Err(_) => {}
            }
        }
        written?;
        let _named = self.names.lock();
        std::fs::rename(&staged, &target)?;
        self.footprints.renamed(&staged, &target)
    }

    fn acquire_lock(&self, lock: &Lock) -> Result<DirectoryLock, LockError> {
        self.inner.acquire_lock(lock)
    }

    fn watch(&self, watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        self.inner.watch(watch_callback)
    }

    fn sync_directory(&self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
