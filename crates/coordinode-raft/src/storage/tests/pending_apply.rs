//! A Raft apply waiting for its next entry holds no partition copy back: the
//! apply gate is held while entries are ready and let go between whole
//! entries while the next one is not, whether it waits on a later call, a log
//! read or the log's own writer. A copy installed meanwhile lands at its exact
//! position, the entry it covers is skipped and the next one applied once.

use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
use futures_util::{StreamExt, stream};
use openraft::entry::RaftEntry;

use super::*;

/// What the apply's input waits on when the copy is installed.
#[derive(Clone, Copy)]
enum Wait {
    /// The ready entries were applied by an earlier call.
    BetweenCalls,
    /// The next entries are still being read from the log's segments.
    NextChunk,
    /// The next entry is not written to the log yet.
    LocalWriter,
}

/// Restores the held log reads when the scenario ends, a failed one too.
struct OpenOnDrop(Arc<segment_reads::Gate>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// Apply `n` entries, the last an increment of the counter, then let the
/// input wait as `wait` says while a copy of the counter partition one entry
/// ahead is installed: the install goes through while the apply waits, and
/// once the input comes the covered increment is skipped and the following
/// one applied, leaving the counter at 3.
async fn copy_installed_while_the_apply_waits(wait: Wait) {
    let dir = tempfile::tempdir().expect("tempdir");
    let disk = Arc::new(segment_reads::Gate::default());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
    .with_fs(Arc::new(segment_reads::HeldReads {
        gate: Arc::clone(&disk),
    }));
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    // A long prefix reads in chunks; the writer's case needs one entry.
    let n = if matches!(wait, Wait::LocalWriter) {
        1
    } else {
        1024
    };
    let mut written: Vec<_> = (1..n).map(|i| Entry::new_blank(log_id(1, i))).collect();
    written.extend([
        two_tree_merge_entry(n, 1000 * n),
        two_tree_merge_entry(n + 1, 1000 * (n + 1)),
        two_tree_merge_entry(n + 2, 1000 * (n + 2)),
    ]);
    {
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open the log");
        append_durable(&mut store, written).await;
    }
    let mut store = LogStore::open(Arc::clone(&engine)).expect("open the log");
    let mut reader = store.get_log_reader().await;
    let mut ready = reader
        .try_get_log_entries(1..n + 1)
        .await
        .expect("the first entries");
    assert_eq!(ready.len(), usize::try_from(n).expect("small"));

    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let gate = Arc::clone(&sm.gate);
    let applied = sm.subscribe_applied();
    let (writer, written_through) = tokio::sync::watch::channel(Some(n));
    if matches!(wait, Wait::LocalWriter) {
        sm.log_written = Some(written_through);
    }
    if matches!(wait, Wait::BetweenCalls) {
        apply_entries(&mut sm, std::mem::take(&mut ready)).await;
    }

    let reads_open = OpenOnDrop(Arc::clone(&disk));
    if !matches!(wait, Wait::LocalWriter) {
        disk.shut();
    }
    let read = tokio::spawn(async move {
        reader
            .try_get_log_entries(n + 1..n + 3)
            .await
            .expect("the later entries")
    });
    if !matches!(wait, Wait::LocalWriter) {
        let held = Arc::clone(&disk);
        assert!(
            tokio::task::spawn_blocking(move || held.wait_held())
                .await
                .expect("join"),
            "the later entries' read waits on the disk"
        );
    }
    let later: std::pin::Pin<Box<dyn futures_util::Stream<Item = Entry> + Send>> =
        if matches!(wait, Wait::LocalWriter) {
            Box::pin(stream::iter(read.await.expect("join")))
        } else {
            Box::pin(stream::once(async move { stream::iter(read.await.expect("join")) }).flatten())
        };
    let input =
        stream::iter(ready.into_iter().map(|e| Ok((e, None)))).chain(later.map(|e| Ok((e, None))));
    let mut applying = Box::pin(sm.apply(Box::pin(input)));
    if !matches!(wait, Wait::BetweenCalls) {
        assert!(
            futures_util::poll!(&mut applying).is_pending(),
            "the apply waits for its next entry"
        );
    }
    assert_eq!(*applied.borrow(), n, "every ready entry is applied");

    // The gate is free while the apply waits, at the position it reached.
    let free = match gate.state.try_lock() {
        Ok(state) => {
            assert_eq!(state.last, Some(log_id(1, n)));
            assert_eq!(state.applies.next(), n + 1);
            true
        }
        Err(_) => false,
    };
    let installer = Arc::clone(&engine);
    let mut install = tokio::task::spawn_blocking(move || {
        let copy = PartitionCopy {
            rows: vec![(b"counter:degree:1".to_vec(), 2i64.to_le_bytes().to_vec())],
            position: Some(RaftPosition {
                next: n + 2,
                payload: rmp_serde::to_vec(&log_id(1, n + 1)).expect("encode"),
            }),
        };
        installer.install_partition(Partition::Counter, &copy, true)
    });
    // A free gate lets the install finish before the input comes.
    let installed_first = if free {
        Some((&mut install).await.expect("join"))
    } else {
        None
    };
    drop(reads_open);
    writer.send_replace(Some(n + 2));
    applying.await.expect("the apply resumes");
    let installed = match installed_first {
        Some(installed) => installed,
        None => install.await.expect("join"),
    };

    assert!(free, "the waiting apply held the gate");
    installed.expect("the copy installs at its position");
    assert_eq!(*applied.borrow(), n + 2, "the apply reached the last entry");
    let counter = engine
        .get(Partition::Counter, b"counter:degree:1")
        .expect("read")
        .expect("the counter");
    assert_eq!(
        counter.as_ref(),
        3i64.to_le_bytes().as_slice(),
        "the covered increment is skipped and the next applied once"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_lands_between_two_apply_calls() {
    copy_installed_while_the_apply_waits(Wait::BetweenCalls).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_lands_while_the_next_entries_are_read() {
    copy_installed_while_the_apply_waits(Wait::NextChunk).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_lands_while_the_next_entry_is_unwritten() {
    copy_installed_while_the_apply_waits(Wait::LocalWriter).await;
}
