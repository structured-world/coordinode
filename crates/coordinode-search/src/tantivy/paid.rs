//! The memory of documents read for a search, charged before it is taken.
//!
//! The documents are made searchable by a segment writer into files kept in
//! memory. [`PaidMemory`] is their charge: the files are charged as they are
//! written, [`Preparing`] charges a text's tokens a block at a time while
//! they are made, and [`Building`] what the writer and the term counts can
//! grow by with a document before the document is made of them and added. The
//! charge is raised some way ahead, so once for many small documents and
//! otherwise once for a block or file growth, never per token.

use std::fmt;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, Meter, QueryCharge};
use parking_lot::Mutex;
use tantivy::directory::error::{DeleteError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    AntiCallToken, Directory, FileHandle, RamDirectory, TerminatingWrite, WatchCallback,
    WatchHandle, WritePtr,
};
use tantivy::tokenizer::{MAX_TOKEN_LEN, PreTokenizedString, Token};

use super::corpus::TermCounts;
use super::{TextSearchError, stored_words};

/// One query's charge for a set of documents, shared by the files it pays
/// for and returned with the last of them.
#[derive(Debug, Clone)]
pub(super) struct PaidMemory(Arc<Mutex<Paid>>);

#[derive(Debug)]
struct Paid {
    charge: QueryCharge,
    /// Held by the files, and by their writers while they are written.
    files: u64,
    /// Held besides them: the segment writer and the term counts.
    working: u64,
    /// Why growth was refused. Tantivy passes on an I/O error in its place.
    refused: Option<BudgetStop>,
}

impl Paid {
    /// How far ahead the charge is raised, when the limit allows it.
    const STEP: u64 = 64 << 10;

    /// Raise the charge to what is about to be held. It is lowered only by
    /// [`PaidMemory::settle`], so memory let go and taken again is not a
    /// change of the query's shared counter.
    fn cover(&mut self) -> Result<(), BudgetStop> {
        let needed = self.files + self.working;
        let paid = self.charge.bytes();
        if needed <= paid {
            return Ok(());
        }
        let short = needed - paid;
        if self.charge.grow(short + Self::STEP).is_ok() {
            return Ok(());
        }
        let grown = self.charge.grow(short);
        if let Err(stop) = &grown {
            self.refused = Some(*stop);
        }
        grown
    }
}

impl PaidMemory {
    /// Documents charged to `charge`, which holds nothing yet.
    pub(super) fn new(charge: QueryCharge) -> Self {
        debug_assert_eq!(charge.bytes(), 0, "a charge of other memory");
        Self(Arc::new(Mutex::new(Paid {
            charge,
            files: 0,
            working: 0,
            refused: None,
        })))
    }

    /// Charge `bytes` for what is held besides the files, in place of what
    /// was charged for it before.
    fn working(&self, bytes: u64) -> Result<(), BudgetStop> {
        let mut paid = self.0.lock();
        paid.working = bytes;
        paid.cover()
    }

    /// Charge a file holding `held` bytes for `bytes` instead.
    fn file(&self, held: &mut u64, bytes: u64) -> Result<(), BudgetStop> {
        let mut paid = self.0.lock();
        // `files` counts `held` since this file was last charged.
        paid.files = paid.files - *held + bytes;
        *held = bytes;
        paid.cover()
    }

    /// The build is over: keep the charge of `bytes`, all that is still
    /// held, and return the rest.
    pub(super) fn settle(&self, bytes: u64) -> Result<(), BudgetStop> {
        let mut paid = self.0.lock();
        paid.files = bytes;
        paid.working = 0;
        paid.cover()?;
        let unused = paid.charge.bytes() - bytes;
        paid.charge.shrink(unused);
        Ok(())
    }

    /// `e` as the search fails with it: the refusal that caused it, if one
    /// did.
    pub(super) fn failure(&self, e: tantivy::TantivyError) -> TextSearchError {
        match self.0.lock().refused {
            Some(stop) => TextSearchError::Budget(stop),
            None => e.into(),
        }
    }

    /// Bytes charged now.
    pub(super) fn bytes(&self) -> u64 {
        self.0.lock().charge.bytes()
    }
}

/// Bytes of one page of the writer's arenas. It takes them whole.
const PAGE: u64 = 1 << 20;
/// Slots of the writer's term table at first, for the memory budget it is
/// given, and the bytes of one.
const FIRST_SLOTS: u64 = 1 << 15;
const SLOT: u64 = 8;
/// What of fixed size the writer does not count: the compressor's table, a
/// buffer for each of its files and the first room of its lists.
const BUFFERS: u64 = 256 << 10;
/// The writer's arenas, each with a page from the start: of the postings, of
/// the terms, of the column values, and of the column names of each of six
/// types.
const ARENAS: u64 = 9;
/// What a new writer holds: the first pages, the term table, and its buffers.
const NEW_WRITER: u64 = ARENAS * PAGE + FIRST_SLOTS * SLOT + BUFFERS;
/// The most the columns take for one document: its node id and what it takes
/// as stored, each at most 14 bytes with the document's number, in blocks that
/// double.
const COLUMNS: u64 = 64;
/// The most one occurrence of a term adds to the postings besides the term's
/// text. It writes three numbers of at most 5, 5 and 1 bytes into blocks
/// that double from 8 bytes, each with a 4-byte link: at most three times
/// what is written and 12. A new term adds its key's 6 bytes and the 24 of
/// its recorder.
const OCCURRENCE: u64 = 75;
/// The largest block of a term's postings with its link. An occurrence that
/// fills a term's last block takes one as large as all the term's before it,
/// up to this.
const BLOCK: u64 = (32 << 10) + 4;
/// The two numbers a document is indexed by, each as a term of its own.
const NUMBERS: u64 = 2;
/// The stored documents gathered before they are compressed as one block.
pub(super) const STORE_BLOCK: u64 = 16 << 10;
/// The numbers of a document as stored, its lengths, and its place in the
/// block.
pub(super) const STORED_DOCUMENT: u64 = 64;
/// A token in memory besides its text: its place in a list that doubles and
/// the least a text is allocated as.
const TOKEN: u64 = 2 * core::mem::size_of::<Token>() as u64 + 16;
/// A token of a document's text besides the token itself, as the document
/// holds it: a JSON object of five named fields, 71 bytes of names and
/// punctuation and at most 31 of digits.
const TOKEN_JSON: u64 = 102;
/// What a term takes while the segment's files are written: 32 bytes in the
/// list the terms are sorted in, at most 32 for its branches in the cache of
/// dictionary nodes, and its places in the files gathered before they are
/// written, under 48 in lists that double.
const TERM_WRITTEN: u64 = 160;
/// The dictionary nodes its builder keeps, and the room of one with its few
/// branches. There is no more than a node for each byte of the terms.
const CACHED_NODES: u64 = 20_000;
const CACHED_NODE: u64 = 96;
/// A node of the dictionary not finished yet, and how many the builder has
/// room for at first. While a key is added, every byte of it is one: they
/// are finished when a key without it follows.
const OPEN_NODE: u64 = 64;
const FIRST_OPEN_NODES: u64 = 64;

/// The charge of a segment while it is built.
pub(super) struct Building<'m> {
    memory: &'m PaidMemory,
    /// Documents added, the distinct terms of their text and its bytes.
    docs: u64,
    terms: usize,
    term_text: u64,
    /// Bytes of the longest text the writer keeps a term of.
    longest: u64,
    /// The most all documents so far, with the one last charged for, take in
    /// the arenas of the postings and of the terms.
    postings: u64,
    /// Their bytes as stored.
    stored: u64,
}

impl<'m> Building<'m> {
    /// Charge what the segment writer takes to begin with. It must not be
    /// made before this.
    pub(super) fn begin(memory: &'m PaidMemory) -> Result<Self, BudgetStop> {
        memory.working(NEW_WRITER)?;
        Ok(Self {
            memory,
            docs: 0,
            terms: 0,
            term_text: 0,
            longest: 0,
            postings: 0,
            stored: 0,
        })
    }

    /// What the term counts hold.
    fn counts(&self) -> u64 {
        TermCounts::table_bytes(self.terms) + self.term_text
    }

    /// The writer's term table for `terms` terms: it doubles once half full.
    fn slots(terms: u64) -> u64 {
        (2 * terms + 1).next_power_of_two().max(FIRST_SLOTS)
    }

    /// Terms the writer holds: those counted, and the numbers documents are
    /// indexed by.
    fn writer_terms(&self) -> u64 {
        self.terms as u64 + NUMBERS * self.docs
    }

    /// The meter of tokenizing the next text, beside a writer that holds
    /// `writer` bytes now.
    pub(super) fn preparing(&self, writer: usize) -> Preparing<'m> {
        Preparing {
            memory: self.memory,
            held: writer as u64 + self.per_document() + self.counts() + BUFFERS,
        }
    }

    /// Charge the most that making a document of `body` and adding it can
    /// take, `body` with it, to a writer that holds `writer` bytes now.
    pub(super) fn before(
        &mut self,
        writer: usize,
        body: &PreTokenizedString,
    ) -> Result<(), BudgetStop> {
        let writer = writer as u64;
        let tokens = &body.tokens;
        let text = body.text.len() as u64;
        let count = tokens.len() as u64;
        let mut token_text = 0;
        for token in tokens {
            let len = token.text.len();
            token_text += len as u64;
            // A longer one the writer drops.
            if len <= MAX_TOKEN_LEN {
                self.longest = self.longest.max(len as u64);
            }
        }
        // The document keeps its text and tokens as JSON. While it is made,
        // the text is there as given and copied, that JSON in one buffer and
        // the document's in another, both doubling. While it is added, the
        // JSON is read back twice at most; the tokens' texts are listed
        // beside all of it.
        let as_given = text + token_text + count * TOKEN;
        let as_json = escaped(&body.text)
            + tokens.iter().map(|token| escaped(&token.text)).sum::<u64>()
            + count * TOKEN_JSON;
        let document = 4 * as_given + 6 * as_json;
        let occurrences = count + NUMBERS;
        let written = occurrences * OCCURRENCE + token_text;
        // What does not fit the rest of a page leaves it unused; the longest
        // piece, a term, is a sixteenth of one.
        let fitted = |bytes: u64| bytes + bytes / 8;
        // Two bounds hold for the pages after this document. By what is held
        // now: the last page may be full, and together the blocks taken are
        // no larger than those there. By all that was written: from none.
        // What is written is shared by two arenas, so by the first bound each
        // may begin a page for its part.
        let more = fitted(written + (occurrences * BLOCK).min(self.postings));
        self.postings += written;
        let by_held = (more.div_ceil(PAGE) + 1) * PAGE;
        let by_all = (fitted(self.postings).div_ceil(PAGE) - 1) * PAGE;
        let postings = by_held.min(by_all);
        // The numbers of a document, in the arena of the column values.
        let columns = (COLUMNS * (self.docs + 1)) / PAGE * PAGE;
        let now = Self::slots(self.writer_terms());
        let after = Self::slots(self.writer_terms() + occurrences);
        let table = if after > now {
            // The new one, filled from the one half its size.
            (after + after / 2) * SLOT
        } else {
            0
        };
        // The document as stored, its text and its words with their places,
        // joins the block being gathered: that buffer as it is
        // doubled, and the compressed copy of it.
        let stored = text + stored_words::encoded_len(tokens) as u64 + STORED_DOCUMENT;
        self.stored += stored;
        let store = 4 * (STORE_BLOCK + stored);
        // The counts beside the table they are moved to, and the list the
        // distinct tokens are found in.
        let counts = self.counts()
            + TermCounts::table_bytes(self.terms + tokens.len())
            + token_text
            + count * core::mem::size_of::<&str>() as u64;
        self.memory.working(
            writer
                + document
                + postings
                + columns
                + table
                + store
                + self.per_document()
                + counts
                + BUFFERS,
        )
    }

    /// The document was added to a writer that holds `writer` bytes now, and
    /// `first_held` bytes of its terms to the counts, which hold `terms`
    /// terms.
    pub(super) fn added(&mut self, writer: usize, terms: usize, first_held: u64) {
        self.docs += 1;
        self.terms = terms;
        self.term_text += first_held;
        debug_assert!(
            writer as u64 + self.counts() <= self.memory.0.lock().working,
            "documents grew past what was charged for them: {writer} and {} of {}",
            self.counts(),
            self.memory.0.lock().working,
        );
    }

    /// Charge what turning a writer that holds `writer` bytes and `tokens`
    /// tokens into files takes besides the files.
    pub(super) fn before_files(&self, writer: usize, tokens: u64) -> Result<(), BudgetStop> {
        let key_bytes = self.term_text + self.writer_terms() * 8;
        // The open nodes of the longest key, in a list that doubles: the one
        // with room for them beside the one half its size. The key itself is
        // kept once more, to compare the next with. A key is a term's bytes
        // alone, and each field has a dictionary of its own, written after
        // the one before is closed: a text, or the 8 bytes of a number.
        let key = self.longest.max(8);
        let open = (key + 1).next_power_of_two().max(FIRST_OPEN_NODES);
        let terms = self.writer_terms() * TERM_WRITTEN
            + key_bytes.min(CACHED_NODES) * CACHED_NODE
            + (open + open / 2) * OPEN_NODE
            + 2 * key;
        // One term's postings read out of their blocks: 11 bytes and a
        // position an occurrence at most, into buffers that double.
        let postings = 3 * (11 + 4) * tokens;
        // Under a page more: the empty slots of the cache of dictionary
        // nodes.
        self.memory.working(
            writer as u64 + terms + postings + self.per_document() + self.counts() + PAGE + BUFFERS,
        )
    }

    /// What the writer keeps for each document outside its own count: its
    /// operation number and its length by field, in vectors that double.
    fn per_document(&self) -> u64 {
        32 * (self.docs + 1)
    }

    /// The build is over and `files` is all it left: keep the charge of that,
    /// of the counts, and of the stored documents once more, which their
    /// reader keeps decompressed after a search has read them.
    pub(super) fn finish(self, files: usize) -> Result<(), BudgetStop> {
        self.memory
            .settle(files as u64 + self.counts() + self.stored)
    }
}

/// Charges what tokenizing one text reserves, each block before it is taken,
/// beside what the build already holds.
pub(super) struct Preparing<'m> {
    memory: &'m PaidMemory,
    held: u64,
}

impl Meter for Preparing<'_> {
    type Stop = BudgetStop;

    fn work(&mut self, _units: u64) -> Result<(), BudgetStop> {
        Ok(())
    }

    fn scratch(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.held += bytes;
        self.memory.working(self.held)
    }
}

/// The bytes of `text` inside a JSON string.
fn escaped(text: &str) -> u64 {
    text.bytes()
        .map(|byte| match byte {
            b'"' | b'\\' => 2,
            // A control character by its number, a few of them shorter.
            0..0x20 => 6,
            _ => 1,
        })
        .sum()
}

/// Files in memory, each charged before it grows. For one segment, written
/// once and then only read.
#[derive(Clone)]
pub(super) struct PaidDirectory {
    files: RamDirectory,
    memory: PaidMemory,
}

impl PaidDirectory {
    pub(super) fn new(memory: PaidMemory) -> Self {
        Self {
            files: RamDirectory::create(),
            memory,
        }
    }

    /// The bytes of the files.
    pub(super) fn held(&self) -> usize {
        self.files.total_mem_usage()
    }
}

impl fmt::Debug for PaidDirectory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PaidDirectory")
            .field("held", &self.held())
            .finish()
    }
}

/// A file being written, a file of the directory once it is complete.
struct PaidWriter {
    path: PathBuf,
    data: Vec<u8>,
    /// What is charged for it.
    held: u64,
    into: PaidDirectory,
}

impl Write for PaidWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let len = self.data.len() + buf.len();
        if len > self.data.capacity() {
            let room = len.max(2 * self.data.capacity());
            // Twice: beside it, first the buffer it replaces and in the end
            // the file made of it, neither of them larger.
            self.into
                .memory
                .file(&mut self.held, 2 * room as u64)
                .map_err(io::Error::other)?;
            self.data.reserve_exact(room - self.data.len());
        }
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TerminatingWrite for PaidWriter {
    fn terminate_ref(&mut self, _: AntiCallToken) -> io::Result<()> {
        self.into.files.atomic_write(&self.path, &self.data)?;
        let len = self.data.len() as u64;
        self.data = Vec::new();
        let done = self.into.memory.file(&mut self.held, len);
        // The directory's now, not this writer's to return.
        self.held = 0;
        done.map_err(io::Error::other)
    }
}

impl Drop for PaidWriter {
    fn drop(&mut self) {
        self.into.memory.0.lock().files -= self.held;
    }
}

impl Directory for PaidDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        self.files.get_file_handle(path)
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        self.files.delete(path)
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        self.files.exists(path)
    }

    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        let taken = self.files.exists(path).map_err(|e| {
            OpenWriteError::wrap_io_error(io::Error::other(e.to_string()), path.to_path_buf())
        })?;
        if taken {
            return Err(OpenWriteError::FileAlreadyExists(path.to_path_buf()));
        }
        Ok(BufWriter::new(Box::new(PaidWriter {
            path: path.to_path_buf(),
            data: Vec::new(),
            held: 0,
            into: self.clone(),
        })))
    }

    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        self.files.atomic_read(path)
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        // The index's own small records, a few of them for the segment: each
        // is counted, one replacing another too, until the build is settled.
        self.memory
            .file(&mut 0, data.len() as u64)
            .map_err(io::Error::other)?;
        self.files.atomic_write(path, data)
    }

    fn watch(&self, watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        self.files.watch(watch_callback)
    }

    fn sync_directory(&self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
