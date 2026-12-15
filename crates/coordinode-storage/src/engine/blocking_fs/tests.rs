use super::*;
use coordinode_core::blocking::{Hooks, Section};
use std::cell::Cell;
use std::io::Write as _;

std::thread_local! {
    static STEPPED: Cell<u32> = const { Cell::new(0) };
}

fn step_aside(work: &mut dyn FnMut()) {
    STEPPED.with(|c| c.set(c.get() + 1));
    work();
}

fn stay() {}

fn never() -> u64 {
    0
}

fn section() -> Section {
    Section::enter(Hooks {
        step_aside,
        give_up_worker: stay,
        clock: never,
        portion_ends: u64::MAX,
    })
}

fn stepped() -> u32 {
    STEPPED.with(Cell::get)
}

fn fs_with_file() -> (BlockingMarkedFs, &'static Path) {
    let inner = lsm_tree::fs::MemFs::new();
    inner.create_dir_all(Path::new("/d")).unwrap();
    inner
        .open(
            Path::new("/d/f"),
            &FsOpenOptions::new().write(true).create(true),
        )
        .unwrap()
        .write_all(b"hello, world")
        .unwrap();
    (BlockingMarkedFs::new(Arc::new(inner)), Path::new("/d/f"))
}

/// A statement run in place steps aside for each read that reaches a file:
/// the open, and the read through the file it opened, each once.
#[test]
fn a_read_reaching_a_file_steps_aside_in_a_section() {
    let (fs, path) = fs_with_file();
    let _section = section();
    let file = fs.open(path, &FsOpenOptions::new().read(true)).unwrap();
    assert_eq!(stepped(), 1, "the open");
    let mut buf = [0u8; 5];
    assert_eq!(file.read_at(&mut buf, 7).unwrap(), 5);
    assert_eq!(&buf, b"world");
    assert_eq!(stepped(), 2, "the read");
}

/// Off a section the same reads run as they did, and step nowhere.
#[test]
fn reads_off_a_section_run_as_is() {
    let (fs, path) = fs_with_file();
    let file = fs.open(path, &FsOpenOptions::new().read(true)).unwrap();
    let mut buf = [0u8; 5];
    assert_eq!(file.read_at(&mut buf, 0).unwrap(), 5);
    assert_eq!(&buf, b"hello");
    assert_eq!(stepped(), 0);
}

/// A read queue's wait for reads steps aside once per wait; a wait for none
/// only collects what is back and does not.
#[test]
fn a_queue_wait_for_reads_steps_aside() {
    let (fs, path) = fs_with_file();
    let file: Arc<dyn FsFile> = Arc::from(fs.open(path, &FsOpenOptions::new().read(true)).unwrap());
    let _section = section();
    let mut queue = fs.read_queue();
    queue.submit(QueuedRead {
        tag: 1,
        file,
        offset: 7,
        buf: lsm_tree::fs::QueuedBuf::new(5),
    });
    queue.wait(0, &mut |_| {});
    assert_eq!(stepped(), 0, "a wait for none collects only");
    let mut read = Vec::new();
    queue.wait(1, &mut |done| {
        read.push((done.tag, done.buf.into_slice(), done.result.is_ok()));
    });
    assert_eq!(
        read,
        [(1, Some(lsm_tree::Slice::from(b"world")), true)],
        "the read is the inner file system's"
    );
    assert!(stepped() >= 1, "the wait stepped aside");
}
