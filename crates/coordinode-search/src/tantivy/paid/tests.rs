use coordinode_core::budget::QueryBudget;

use super::*;

fn paid(limit: u64) -> (Arc<QueryBudget>, PaidMemory) {
    let budget = Arc::new(QueryBudget::new(limit));
    let memory = PaidMemory::new(budget.hold_for_query(0).unwrap());
    (budget, memory)
}

fn refusal(memory: &PaidMemory) -> TextSearchError {
    memory.failure(tantivy::TantivyError::InternalError("disguised".into()))
}

/// Text inside a JSON string is counted with what it is escaped by.
#[test]
fn escaped_text_counts_its_escapes() {
    for text in ["plain", "a \"quoted\" \\ one", "línea\tdos\n", "граф"] {
        let written = serde_json_len(text);
        assert!(escaped(text) >= written, "{text:?}");
    }
    assert_eq!(escaped("граф"), 8, "nothing outside ASCII is escaped");
    assert_eq!(escaped("\u{1}"), 6);
}

/// The bytes a JSON writer gives `text`, without the quotes around it.
fn serde_json_len(text: &str) -> u64 {
    text.bytes()
        .map(|byte| match byte {
            b'"' | b'\\' | b'\t' | b'\n' => 2,
            _ => 1,
        })
        .sum()
}

/// A file is charged before it grows and for its length alone once it is
/// complete, whatever its writer took; what is kept of it is returned with
/// the last holder.
#[test]
fn a_file_is_charged_before_it_grows_and_kept_at_its_length() {
    const LEN: usize = 300 << 10;
    let (budget, memory) = paid(1 << 30);
    let directory = PaidDirectory::new(memory.clone());
    let mut file = directory.open_write(Path::new("a")).unwrap();
    for _ in 0..LEN >> 10 {
        file.write_all(&[7; 1 << 10]).unwrap();
        assert!(budget.memory_used() >= memory.0.lock().files);
    }
    file.flush().unwrap();
    assert!(
        memory.0.lock().files >= 2 * LEN as u64,
        "the writer's buffer and the file to be made of it"
    );
    file.terminate().unwrap();
    assert_eq!(memory.0.lock().files, LEN as u64);
    assert_eq!(directory.held(), LEN);

    memory.settle(LEN as u64).unwrap();
    assert_eq!(budget.memory_used(), LEN as u64);
    drop(directory);
    assert_eq!(budget.memory_used(), LEN as u64, "still held here");
    drop(memory);
    assert_eq!(budget.memory_used(), 0);
}

/// Growth past the limit is refused before it is taken, and the I/O error it
/// passes through is told as the refusal it is. Any other failure stays what
/// it was. Bug prevented: a query out of memory failed as a broken index.
#[test]
fn a_refused_file_fails_as_the_refusal() {
    const LIMIT: u64 = 100 << 10;
    let (budget, memory) = paid(LIMIT);
    assert!(
        !matches!(refusal(&memory), TextSearchError::Budget(_)),
        "nothing was refused yet"
    );
    let directory = PaidDirectory::new(memory.clone());
    let mut file = directory.open_write(Path::new("a")).unwrap();
    let written = file.write_all(&[7; 200 << 10]);
    assert!(written.is_err());
    assert!(budget.memory_used() <= LIMIT);
    assert_eq!(directory.held(), 0);
    match refusal(&memory) {
        TextSearchError::Budget(BudgetStop::Memory { limit, .. }) => assert_eq!(limit, LIMIT),
        other => unreachable!("not the refusal: {other}"),
    }
    drop((file, directory, memory));
    assert_eq!(budget.memory_used(), 0);
}

/// A complete file is not written a second time.
#[test]
fn a_file_is_written_once() {
    let (_budget, memory) = paid(1 << 20);
    let directory = PaidDirectory::new(memory);
    let path = Path::new("a");
    directory.open_write(path).unwrap().terminate().unwrap();
    assert!(matches!(
        directory.open_write(path),
        Err(OpenWriteError::FileAlreadyExists(_))
    ));
}

/// Tokenizing charges each block beside what the build holds, and is refused
/// at the block that does not fit.
#[test]
fn tokenizing_is_charged_beside_the_build() {
    let begun = NEW_WRITER + Paid::STEP;
    let (budget, memory) = paid(begun + (1 << 20));
    let building = Building::begin(&memory).unwrap();
    assert_eq!(budget.memory_used(), begun);

    let mut preparing = building.preparing(NEW_WRITER as usize);
    preparing.scratch(512 << 10).unwrap();
    assert!(budget.memory_used() >= NEW_WRITER + (512 << 10));
    let refused = preparing.scratch(1 << 20);
    assert!(matches!(refused, Err(BudgetStop::Memory { .. })));
}
