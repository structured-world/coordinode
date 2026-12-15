//! The engine's file system as the trees see it: every call that reads a
//! device, opens a file or waits for reads in flight is marked as work that
//! may block ([`coordinode_core::blocking::may_block`]).
//!
//! A read served from the block cache never reaches a file system, so a
//! statement run in place on an asynchronous worker steps aside exactly where
//! it would wait on a device, and nowhere else. Off such a worker the marks
//! cost a thread-local read. Everything else goes to the inner file system
//! unchanged, its defaults included.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::blocking::may_block;
use lsm_tree::fs::{
    BlockRead, FileHint, Fs, FsCapabilities, FsDirEntry, FsFile, FsMetadata, FsOpenOptions,
    QueuedRead, ReadBuf, ReadDone, ReadQueue, ReadWake, SyncFailure, SyncMode, SyncTarget,
    WriteIoStats, WriteLifetime,
};
use lsm_tree::io;

/// A file system whose blocking reads are marked.
pub(crate) struct BlockingMarkedFs {
    inner: Arc<dyn Fs>,
}

impl std::fmt::Debug for BlockingMarkedFs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockingMarkedFs").finish_non_exhaustive()
    }
}

impl BlockingMarkedFs {
    /// `inner`, its blocking reads marked.
    pub(crate) fn new(inner: Arc<dyn Fs>) -> Self {
        Self { inner }
    }
}

impl Fs for BlockingMarkedFs {
    fn open(&self, path: &Path, opts: &FsOpenOptions) -> io::Result<Box<dyn FsFile>> {
        let file = may_block(|| self.inner.open(path, opts))?;
        let writes = opts.write || opts.append || opts.create || opts.create_new || opts.truncate;
        // Files written are written by the engine's own workers, never by a
        // statement run in place: only the files read are worth a mark.
        if writes {
            return Ok(file);
        }
        Ok(Box::new(MarkedFile { inner: file }))
    }

    fn read_blocks_batched(&self, reqs: &mut [BlockRead<'_>]) -> io::Result<()> {
        may_block(|| self.inner.read_blocks_batched(reqs))
    }

    fn read_blocks_batched_each(
        &self,
        reqs: &mut [BlockRead<'_>],
        on_read: &mut dyn FnMut(usize, &BlockRead<'_>),
    ) -> io::Result<()> {
        may_block(|| self.inner.read_blocks_batched_each(reqs, on_read))
    }

    fn read_queue(&self) -> Box<dyn ReadQueue + '_> {
        Box::new(MarkedQueue {
            inner: self.inner.read_queue(),
        })
    }

    fn reads_by_descriptor(&self) -> bool {
        self.inner.reads_by_descriptor()
    }

    fn check_descriptor_batch(&self, reqs: &[BlockRead<'_>]) -> io::Result<()> {
        self.inner.check_descriptor_batch(reqs)
    }

    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<FsDirEntry>> {
        may_block(|| self.inner.read_dir(path))
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_file(path)
    }

    fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir_all(path)
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }

    fn same_file(&self, a: &Path, b: &Path) -> io::Result<bool> {
        self.inner.same_file(a, b)
    }

    fn read_link(&self, path: &Path) -> io::Result<Option<PathBuf>> {
        self.inner.read_link(path)
    }

    fn symlink(&self, target: &Path, link: &Path, to_dir: bool) -> io::Result<()> {
        self.inner.symlink(target, link, to_dir)
    }

    fn symlink_to_dir(&self, path: &Path) -> io::Result<bool> {
        self.inner.symlink_to_dir(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }

    fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        may_block(|| self.inner.metadata(path))
    }

    fn sync_directory(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_directory(path)
    }

    fn sync_directory_with(&self, path: &Path, mode: SyncMode) -> io::Result<()> {
        self.inner.sync_directory_with(path, mode)
    }

    fn sync_device(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_device(path)
    }

    fn sync_device_noting(&self, path: &Path) -> Result<(), (io::Error, bool)> {
        self.inner.sync_device_noting(path)
    }

    fn sync_many(&self, targets: &[SyncTarget<'_>]) -> Result<(), SyncFailure> {
        self.inner.sync_many(targets)
    }

    fn exists(&self, path: &Path) -> io::Result<bool> {
        may_block(|| self.inner.exists(path))
    }

    fn hard_link(&self, src: &Path, dst: &Path) -> io::Result<()> {
        self.inner.hard_link(src, dst)
    }

    fn backend_id(&self) -> Option<u64> {
        self.inner.backend_id()
    }

    fn volume_id(&self, path: &Path) -> Option<u64> {
        self.inner.volume_id(path)
    }

    fn capabilities(&self, path: &Path) -> FsCapabilities {
        self.inner.capabilities(path)
    }

    fn idles_between_io_queues(&self, path: &Path) -> bool {
        self.inner.idles_between_io_queues(path)
    }

    fn device_rotates(&self, path: &Path) -> Option<bool> {
        self.inner.device_rotates(path)
    }

    fn try_disable_cow(&self, path: &Path) -> io::Result<()> {
        self.inner.try_disable_cow(path)
    }

    fn punch_hole(&self, path: &Path, offset: u64, len: u64) -> io::Result<()> {
        self.inner.punch_hole(path, offset, len)
    }

    fn reflink_file(&self, src: &Path, dst: &Path) -> io::Result<()> {
        self.inner.reflink_file(src, dst)
    }

    fn truncate_file(&self, path: &Path) -> io::Result<()> {
        self.inner.truncate_file(path)
    }

    fn write_io_stats(&self) -> Option<&Arc<WriteIoStats>> {
        self.inner.write_io_stats()
    }

    fn write_budget(&self) -> Option<&Arc<lsm_tree::write_budget::WriteBudget>> {
        self.inner.write_budget()
    }

    fn hard_link_count(&self, path: &Path) -> io::Result<u64> {
        self.inner.hard_link_count(path)
    }

    fn available_space(&self, path: &Path) -> io::Result<u64> {
        self.inner.available_space(path)
    }

    fn allocated_size(&self, path: &Path) -> io::Result<Option<u64>> {
        self.inner.allocated_size(path)
    }

    fn extent_is_hole(&self, path: &Path, offset: u64, len: u64) -> io::Result<Option<bool>> {
        self.inner.extent_is_hole(path, offset, len)
    }

    fn extent_contains_hole(&self, path: &Path, offset: u64, len: u64) -> io::Result<Option<bool>> {
        self.inner.extent_contains_hole(path, offset, len)
    }
}

/// A file opened for reading, its reads marked.
struct MarkedFile {
    inner: Box<dyn FsFile>,
}

impl std::io::Read for MarkedFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let inner = &mut self.inner;
        may_block(|| inner.read(buf))
    }
}

impl std::io::Write for MarkedFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl std::io::Seek for MarkedFile {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl FsFile for MarkedFile {
    fn sync_all(&self) -> io::Result<()> {
        self.inner.sync_all()
    }

    fn sync_data(&self) -> io::Result<()> {
        self.inner.sync_data()
    }

    fn sync_all_with(&self, mode: SyncMode) -> io::Result<()> {
        self.inner.sync_all_with(mode)
    }

    fn sync_data_with(&self, mode: SyncMode) -> io::Result<()> {
        self.inner.sync_data_with(mode)
    }

    fn metadata(&self) -> io::Result<FsMetadata> {
        self.inner.metadata()
    }

    fn hard_link_count(&self) -> io::Result<u64> {
        self.inner.hard_link_count()
    }

    fn set_len(&self, size: u64) -> io::Result<()> {
        self.inner.set_len(size)
    }

    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        may_block(|| self.inner.read_at(buf, offset))
    }

    fn read_many(&self, regions: &mut [(u64, &mut [u8])]) -> io::Result<()> {
        may_block(|| self.inner.read_many(regions))
    }

    fn read_at_buf(&self, buf: &mut ReadBuf<'_>, offset: u64) -> io::Result<()> {
        may_block(|| self.inner.read_at_buf(buf, offset))
    }

    fn read_many_buf(&self, regions: &mut [(u64, ReadBuf<'_>)]) -> io::Result<()> {
        may_block(|| self.inner.read_many_buf(regions))
    }

    fn backing_fd(&self) -> Option<i32> {
        self.inner.backing_fd()
    }

    fn lock_exclusive(&self) -> io::Result<()> {
        self.inner.lock_exclusive()
    }

    fn try_lock_exclusive(&self) -> io::Result<bool> {
        self.inner.try_lock_exclusive()
    }

    fn hint(&self, hint: FileHint) -> io::Result<()> {
        self.inner.hint(hint)
    }

    fn prefetch(&self, offset: u64, len: u64) -> io::Result<()> {
        self.inner.prefetch(offset, len)
    }

    fn start_writeback(&self, offset: u64, len: u64) -> io::Result<()> {
        self.inner.start_writeback(offset, len)
    }

    fn reserve(&self, offset: u64, len: u64) -> io::Result<()> {
        self.inner.reserve(offset, len)
    }

    fn release_reserved(&self, offset: u64, len: u64) -> io::Result<()> {
        self.inner.release_reserved(offset, len)
    }

    fn set_write_lifetime(&self, lifetime: WriteLifetime) -> io::Result<()> {
        self.inner.set_write_lifetime(lifetime)
    }
}

/// A read queue whose waits for reads in flight are marked.
struct MarkedQueue<'a> {
    inner: Box<dyn ReadQueue + 'a>,
}

impl ReadQueue for MarkedQueue<'_> {
    fn submit(&mut self, read: QueuedRead) {
        self.inner.submit(read);
    }

    fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    fn held(&self) -> usize {
        self.inner.held()
    }

    fn issues_at_wait_for_none(&self) -> bool {
        self.inner.issues_at_wait_for_none()
    }

    fn take_kept(&mut self) -> Vec<QueuedRead> {
        self.inner.take_kept()
    }

    fn wait(&mut self, min: usize, on_done: &mut dyn FnMut(ReadDone)) {
        // A wait for none only collects what is back.
        if min == 0 {
            self.inner.wait(min, on_done);
            return;
        }
        let inner = &mut self.inner;
        may_block(|| inner.wait(min, on_done));
    }

    fn set_wake(&mut self, wake: Arc<dyn ReadWake>) -> bool {
        self.inner.set_wake(wake)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
