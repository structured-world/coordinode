//! Segment file: writer and reader for oplog segments.
//!
//! ## On-disk layout
//!
//! ```text
//! ┌──────────────────────────────────────────┐
//! │  Header  18B                             │
//! │    MAGIC        4B  = b"OPLO"            │
//! │    version      2B  LE                   │
//! │    shard_id     4B  LE                   │
//! │    first_index  8B  LE                   │
//! ├──────────────────────────────────────────┤
//! │  Entry  ×N                               │
//! │    varint(payload_len)  1-10B            │
//! │    msgpack_bytes        payload_len B    │
//! │    crc32_le             4B               │
//! ├──────────────────────────────────────────┤
//! │  Footer  32B                             │
//! │    entry_count   4B  LE                  │
//! │    first_ts      8B  LE                  │
//! │    last_ts       8B  LE                  │
//! │    total_bytes   8B  LE                  │
//! │    crc32_le      4B  (covers first 28B)  │
//! └──────────────────────────────────────────┘
//! ```

use std::io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::engine::config::SyncMethod;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::OplogEntry;

/// Oplog segment magic bytes.
pub const MAGIC: [u8; 4] = *b"OPLO";
/// Segment format version.
pub const FORMAT_VERSION: u16 = 1;
/// Header size in bytes.
pub const HEADER_SIZE: u64 = 18;
/// Footer size in bytes.
pub const FOOTER_SIZE: u64 = 32;

#[inline]
fn io_err(e: impl std::fmt::Display) -> StorageError {
    StorageError::Io(e.to_string())
}

// ── Varint (unsigned LEB128) ─────────────────────────────────────────────────

/// Encode `value` as unsigned LEB128 into `out`.
pub(crate) fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Decode an unsigned LEB128 varint from `reader`.
pub(crate) fn decode_varint<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut result: u64 = 0;
    let mut shift = 0u32;
    loop {
        let mut buf = [0u8; 1];
        reader.read_exact(&mut buf)?;
        let byte = buf[0];
        // Guard against overflow before shifting
        if shift < 64 {
            result |= ((byte & 0x7F) as u64) << shift;
        }
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift >= 70 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint overflow: more than 10 continuation bytes",
            ));
        }
    }
    Ok(result)
}

// ── Header ───────────────────────────────────────────────────────────────────

/// Decoded segment header.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentHeader {
    pub version: u16,
    pub shard_id: u32,
    pub first_index: u64,
}

fn write_header<W: Write>(w: &mut W, shard_id: u32, first_index: u64) -> io::Result<()> {
    w.write_all(&MAGIC)?;
    w.write_all(&FORMAT_VERSION.to_le_bytes())?;
    w.write_all(&shard_id.to_le_bytes())?;
    w.write_all(&first_index.to_le_bytes())?;
    Ok(())
}

fn read_header<R: Read>(r: &mut R) -> StorageResult<SegmentHeader> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if magic != MAGIC {
        return Err(StorageError::Io(format!(
            "invalid oplog magic: expected {:?}, got {:?}",
            MAGIC, magic
        )));
    }

    let mut ver_buf = [0u8; 2];
    r.read_exact(&mut ver_buf).map_err(io_err)?;
    let version = u16::from_le_bytes(ver_buf);

    let mut shard_buf = [0u8; 4];
    r.read_exact(&mut shard_buf).map_err(io_err)?;
    let shard_id = u32::from_le_bytes(shard_buf);

    let mut idx_buf = [0u8; 8];
    r.read_exact(&mut idx_buf).map_err(io_err)?;
    let first_index = u64::from_le_bytes(idx_buf);

    Ok(SegmentHeader {
        version,
        shard_id,
        first_index,
    })
}

// ── Footer ───────────────────────────────────────────────────────────────────

/// Decoded segment footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentFooter {
    pub entry_count: u32,
    pub first_ts: u64,
    pub last_ts: u64,
    /// Total bytes in the entries section (sum of all serialized entry frames).
    pub total_bytes: u64,
}

fn write_footer<W: Write>(w: &mut W, footer: &SegmentFooter) -> io::Result<()> {
    let mut buf = [0u8; 28];
    buf[0..4].copy_from_slice(&footer.entry_count.to_le_bytes());
    buf[4..12].copy_from_slice(&footer.first_ts.to_le_bytes());
    buf[12..20].copy_from_slice(&footer.last_ts.to_le_bytes());
    buf[20..28].copy_from_slice(&footer.total_bytes.to_le_bytes());

    let checksum = crc32fast::hash(&buf);
    w.write_all(&buf)?;
    w.write_all(&checksum.to_le_bytes())?;
    Ok(())
}

fn read_footer<R: Read>(r: &mut R) -> StorageResult<SegmentFooter> {
    let mut buf = [0u8; 32];
    r.read_exact(&mut buf).map_err(io_err)?;

    let expected = crc32fast::hash(&buf[..28]);
    let actual = u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]);
    if expected != actual {
        return Err(StorageError::ChecksumMismatch {
            expected,
            actual,
            context: "segment footer".to_string(),
        });
    }

    let entry_count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let first_ts = u64::from_le_bytes([
        buf[4], buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11],
    ]);
    let last_ts = u64::from_le_bytes([
        buf[12], buf[13], buf[14], buf[15], buf[16], buf[17], buf[18], buf[19],
    ]);
    let total_bytes = u64::from_le_bytes([
        buf[20], buf[21], buf[22], buf[23], buf[24], buf[25], buf[26], buf[27],
    ]);

    Ok(SegmentFooter {
        entry_count,
        first_ts,
        last_ts,
        total_bytes,
    })
}

/// `true` when the last `FOOTER_SIZE` bytes of `data` are a footer whose
/// checksum holds, i.e. the segment was sealed.
fn has_valid_footer(data: &[u8]) -> bool {
    let Some(start) = data.len().checked_sub(FOOTER_SIZE as usize) else {
        return false;
    };
    start >= HEADER_SIZE as usize && read_footer(&mut Cursor::new(&data[start..])).is_ok()
}

/// `true` when the segment at `path` is sealed: its last `FOOTER_SIZE` bytes
/// are a footer whose checksum holds and whose entry bytes span exactly the
/// file between header and footer. Reads only the footer. A sealed segment is
/// never written again, so the answer holds for as long as the file exists.
///
/// # Errors
///
/// The file cannot be opened or read.
pub(crate) fn is_sealed(path: &Path) -> StorageResult<bool> {
    Ok(sealed_footer(path)?.is_some())
}

/// The footer of the segment at `path` when it is sealed (see
/// [`is_sealed`]); `None` otherwise. Reads only the footer.
///
/// # Errors
///
/// The file cannot be opened or read.
pub(crate) fn sealed_footer(path: &Path) -> StorageResult<Option<SegmentFooter>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| StorageError::Io(format!("open segment {path:?}: {e}")))?;
    let len = file
        .metadata()
        .map_err(|e| StorageError::Io(format!("stat segment {path:?}: {e}")))?
        .len();
    let Some(entries) = len.checked_sub(HEADER_SIZE + FOOTER_SIZE) else {
        return Ok(None);
    };
    file.seek(SeekFrom::Start(len - FOOTER_SIZE))
        .map_err(|e| StorageError::Io(format!("seek segment {path:?}: {e}")))?;
    let mut tail = [0u8; FOOTER_SIZE as usize];
    file.read_exact(&mut tail)
        .map_err(|e| StorageError::Io(format!("read footer {path:?}: {e}")))?;
    Ok(read_footer(&mut Cursor::new(&tail[..]))
        .ok()
        .filter(|f| f.total_bytes == entries))
}

/// Bytes of a frame a disk lost: a zero length and a zero checksum, which is
/// the checksum of no bytes. No entry encodes to nothing, so a written frame
/// never looks like this.
const LOST_FRAME: [u8; 5] = [0; 5];

/// The complete entries at the start of an entries section, and where they end.
///
/// Parsing stops at the first frame that is incomplete, fails its checksum or
/// does not decode: after a crash that is the write that never finished, and
/// nothing after it was acknowledged.
struct FramePrefix {
    entries: Vec<OplogEntry>,
    /// Offset in the file just past the last complete frame.
    end: u64,
    first_ts: u64,
    last_ts: u64,
}

fn read_frame_prefix(data: &[u8]) -> FramePrefix {
    let mut prefix = FramePrefix {
        entries: Vec::new(),
        end: HEADER_SIZE,
        first_ts: 0,
        last_ts: 0,
    };
    for (entry, end) in parse_frames(data, HEADER_SIZE) {
        if prefix.entries.is_empty() {
            prefix.first_ts = entry.ts;
        }
        prefix.last_ts = entry.ts;
        prefix.entries.push(entry);
        prefix.end = end;
    }
    prefix
}

/// The complete frames of `data` from offset `start` on, each with the
/// offset just past it; parsing stops at the first frame that is incomplete,
/// fails its checksum or does not decode (a write in progress, or the footer
/// of a sealed segment).
pub(crate) fn parse_frames(data: &[u8], start: u64) -> Vec<(OplogEntry, u64)> {
    let mut cursor = Cursor::new(data);
    cursor.set_position(start);
    let mut frames = Vec::new();
    let total_len = data.len() as u64;
    while let Ok(payload_len) = decode_varint(&mut cursor) {
        let payload_start = cursor.position();
        // `payload_len + 4` cannot overflow a u64 built from a 10-byte varint
        // in practice, but a hostile length must not wrap either.
        let Some(frame_end) = payload_len
            .checked_add(4)
            .and_then(|n| payload_start.checked_add(n))
        else {
            break;
        };
        if frame_end > total_len {
            break;
        }
        let payload = &data[payload_start as usize..(payload_start + payload_len) as usize];
        let crc_at = (payload_start + payload_len) as usize;
        let crc = u32::from_le_bytes([
            data[crc_at],
            data[crc_at + 1],
            data[crc_at + 2],
            data[crc_at + 3],
        ]);
        if crc32fast::hash(payload) != crc {
            break;
        }
        let Ok(entry) = OplogEntry::decode(payload) else {
            break;
        };
        frames.push((entry, frame_end));
        cursor.set_position(frame_end);
    }
    frames
}

/// The complete frames of the segment at `path` from byte `offset` on (at
/// least [`HEADER_SIZE`], the first frame), each with the offset just past
/// it. Only the bytes from `offset` are read, so a reader that follows a
/// growing segment pays for what was appended, not for the whole file.
///
/// # Errors
///
/// The file cannot be opened or read, or (when reading from the first frame)
/// its header is not a segment header of this format.
pub fn read_frames_from(path: &Path, offset: u64) -> StorageResult<Vec<(OplogEntry, u64)>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| StorageError::Io(format!("open segment {path:?}: {e}")))?;
    let offset = offset.max(HEADER_SIZE);
    if offset == HEADER_SIZE {
        let mut header = [0u8; HEADER_SIZE as usize];
        file.read_exact(&mut header)
            .map_err(|e| StorageError::Io(format!("read segment header {path:?}: {e}")))?;
        let header = read_header(&mut Cursor::new(&header[..]))?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {path:?}",
                header.version
            )));
        }
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| StorageError::Io(format!("seek segment {path:?}: {e}")))?;
    let mut tail = Vec::new();
    file.read_to_end(&mut tail)
        .map_err(|e| StorageError::Io(format!("read segment {path:?}: {e}")))?;
    Ok(parse_frames(&tail, 0)
        .into_iter()
        .map(|(entry, end)| (entry, offset + end))
        .collect())
}

/// The read buffer a [`FrameCursor`] holds.
pub(crate) const FRAME_CURSOR_BUFFER: usize = 8 << 10;

/// What [`FrameCursor::peek`] finds at the cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Peeked {
    /// A frame whose payload is `len` bytes, holding log entry `index` of
    /// `ops` operations.
    Frame { len: u64, index: u64, ops: u64 },
    /// No complete frame: the end of the segment's frames (its footer, or a
    /// write in progress), or a frame that does not decode.
    End,
}

/// The segment file under a [`FrameCursor`]'s buffer; tests count the bytes
/// read from it.
struct SegmentFile {
    file: std::fs::File,
    #[cfg(test)]
    read: u64,
}

impl Read for SegmentFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        #[cfg(test)]
        {
            self.read += n as u64;
        }
        Ok(n)
    }
}

impl Seek for SegmentFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

/// A segment file read through a buffer that knows where it stands, so a
/// move to a byte already buffered costs no call: frames that follow one
/// another are read from one fill of the buffer.
struct Tracked {
    buf: io::BufReader<SegmentFile>,
    /// The file offset of the next byte the buffer yields.
    pos: u64,
}

impl Tracked {
    /// Move to file offset `to`, keeping the buffer when `to` lies in it.
    fn seek_to(&mut self, to: u64) -> io::Result<()> {
        if to == self.pos {
            return Ok(());
        }
        let delta = i64::try_from(to)
            .ok()
            .zip(i64::try_from(self.pos).ok())
            .map(|(to, pos)| to - pos)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset past i64"))?;
        self.buf.seek_relative(delta)?;
        self.pos = to;
        Ok(())
    }
}

impl Read for Tracked {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.buf.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Reads one segment's frames one at a time, from its first frame on, so a
/// reader allocates for the frames it takes and none for those it passes:
/// a frame's length and log index are read before its payload is.
pub(crate) struct FrameCursor {
    file: Tracked,
    path: PathBuf,
    /// The segment's length when opened: frames past it are not read.
    len: u64,
    /// Where the frame at the cursor starts.
    at: u64,
    /// The peeked frame: its payload's start and length.
    peeked: Option<(u64, u64)>,
    /// The leading bytes of the peeked payload the peek read, its entry's
    /// first fields: its read takes them from here rather than going back.
    head: Vec<u8>,
}

/// Reads through `inner`, keeping a copy of what it read in `head`.
struct Recording<'a, R> {
    inner: R,
    head: &'a mut Vec<u8>,
}

impl<R: Read> Read for Recording<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.head.extend_from_slice(&buf[..n]);
        Ok(n)
    }
}

impl FrameCursor {
    /// A cursor on the first frame of the segment at `path`.
    ///
    /// # Errors
    ///
    /// The file cannot be opened, or its header is not a segment header of
    /// this format.
    pub(crate) fn open(path: &Path) -> StorageResult<Self> {
        Self::open_at(path, HEADER_SIZE)
    }

    /// A cursor on the frame starting at byte `offset` of the segment at
    /// `path` (at least [`HEADER_SIZE`], the first frame), for a reader that
    /// resumes where it stopped. The header is checked when it reads from
    /// the first frame; a later offset was reached through a checked one.
    ///
    /// # Errors
    ///
    /// The file cannot be opened, or (from the first frame) its header is not
    /// a segment header of this format.
    pub(crate) fn open_at(path: &Path, offset: u64) -> StorageResult<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| StorageError::Io(format!("open segment {path:?}: {e}")))?;
        let len = file
            .metadata()
            .map_err(|e| StorageError::Io(format!("stat segment {path:?}: {e}")))?
            .len();
        let mut file = Tracked {
            buf: io::BufReader::with_capacity(
                FRAME_CURSOR_BUFFER,
                SegmentFile {
                    file,
                    #[cfg(test)]
                    read: 0,
                },
            ),
            pos: 0,
        };
        let offset = offset.max(HEADER_SIZE);
        if offset == HEADER_SIZE {
            let mut header = [0u8; HEADER_SIZE as usize];
            file.read_exact(&mut header)
                .map_err(|e| StorageError::Io(format!("read segment header {path:?}: {e}")))?;
            check_header(&header, path)?;
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            len,
            at: offset,
            peeked: None,
            head: Vec::new(),
        })
    }

    /// Where the frame at the cursor starts: just past the last frame
    /// skipped or read.
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// The frame at the cursor: its payload's length and its entry's log
    /// index, read without the rest of the payload.
    ///
    /// # Errors
    ///
    /// The file cannot be read.
    pub(crate) fn peek(&mut self) -> StorageResult<Peeked> {
        self.seek(self.at)?;
        let Ok(len) = decode_varint(&mut self.file) else {
            return Ok(Peeked::End);
        };
        let start = self.file.pos;
        let fits = len
            .checked_add(4)
            .and_then(|n| start.checked_add(n))
            .is_some_and(|end| end <= self.len);
        if !fits {
            return Ok(Peeked::End);
        }
        // An entry is encoded as the array of its fields: its timestamp,
        // term, index and shard come first, then the array of its ops.
        self.head.clear();
        let mut payload = Recording {
            inner: (&mut self.file).take(len),
            head: &mut self.head,
        };
        let fields = (|| {
            rmp::decode::read_array_len(&mut payload).ok()?;
            let _ts: u64 = rmp::decode::read_int(&mut payload).ok()?;
            let _term: u64 = rmp::decode::read_int(&mut payload).ok()?;
            let index: u64 = rmp::decode::read_int(&mut payload).ok()?;
            let _shard: u32 = rmp::decode::read_int(&mut payload).ok()?;
            let ops = rmp::decode::read_array_len(&mut payload).ok()?;
            Some((index, u64::from(ops)))
        })();
        let Some((index, ops)) = fields else {
            return Ok(Peeked::End);
        };
        self.peeked = Some((start, len));
        Ok(Peeked::Frame { len, index, ops })
    }

    /// Move past the peeked frame without reading its payload.
    pub(crate) fn skip(&mut self) {
        if let Some((start, len)) = self.peeked.take() {
            self.at = start + len + 4;
        }
    }

    /// Read the peeked frame's payload, its encoded entry, and move past it;
    /// `None` when its checksum fails.
    ///
    /// # Errors
    ///
    /// Nothing was peeked, or the file cannot be read.
    pub(crate) fn read_payload(&mut self) -> StorageResult<Option<Vec<u8>>> {
        let (start, len) = self
            .peeked
            .take()
            .ok_or_else(|| StorageError::Io("a frame is read before it is peeked".into()))?;
        // The peek read the payload's first bytes and stopped right after
        // them: the rest follows from where the file stands.
        let read = if self.file.pos == start + self.head.len() as u64 {
            self.head.len()
        } else {
            self.seek(start)?;
            0
        };
        // Within the segment's length, checked by the peek.
        let mut payload = vec![0u8; len as usize];
        payload[..read].copy_from_slice(&self.head[..read]);
        let mut crc = [0u8; 4];
        self.file
            .read_exact(&mut payload[read..])
            .and_then(|()| self.file.read_exact(&mut crc))
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", self.path)))?;
        self.at = start + len + 4;
        if crc32fast::hash(&payload) != u32::from_le_bytes(crc) {
            return Ok(None);
        }
        Ok(Some(payload))
    }

    /// Bytes read from the file so far.
    #[cfg(test)]
    pub(crate) fn file_bytes(&self) -> u64 {
        self.file.buf.get_ref().read
    }

    fn seek(&mut self, to: u64) -> StorageResult<()> {
        self.file
            .seek_to(to)
            .map_err(|e| StorageError::Io(format!("seek segment {:?}: {e}", self.path)))
    }
}

/// Up to `len` bytes of the file at `path` from byte `offset`, fewer at its
/// end.
///
/// # Errors
///
/// The file cannot be opened or read.
pub(crate) fn read_span(path: &Path, offset: u64, len: u64) -> StorageResult<Vec<u8>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| StorageError::Io(format!("open segment {path:?}: {e}")))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| StorageError::Io(format!("seek segment {path:?}: {e}")))?;
    let mut data = Vec::new();
    file.take(len)
        .read_to_end(&mut data)
        .map_err(|e| StorageError::Io(format!("read segment {path:?}: {e}")))?;
    Ok(data)
}

/// Refuse `bytes` (at least [`HEADER_SIZE`] of them) unless they open a
/// segment of this format.
///
/// # Errors
///
/// Too short, a wrong magic, or another format version.
pub(crate) fn check_header(bytes: &[u8], path: &Path) -> StorageResult<()> {
    let header = read_header(&mut Cursor::new(bytes))?;
    if header.version != FORMAT_VERSION {
        return Err(StorageError::Io(format!(
            "unsupported oplog version {} in {path:?}",
            header.version
        )));
    }
    Ok(())
}

/// The end of each complete frame at the start of `data` whose checksum
/// holds, relative to `data`, without decoding the payloads. Stops where
/// [`parse_frames`] would for a frame cut short or failing its checksum (a
/// write in progress, or a sealed segment's footer).
pub(crate) fn frame_ends(data: &[u8]) -> Vec<u64> {
    let mut cursor = Cursor::new(data);
    let mut ends = Vec::new();
    let total_len = data.len() as u64;
    while let Ok(payload_len) = decode_varint(&mut cursor) {
        let payload_start = cursor.position();
        let Some(frame_end) = payload_len
            .checked_add(4)
            .and_then(|n| payload_start.checked_add(n))
        else {
            break;
        };
        if frame_end > total_len {
            break;
        }
        // Bounded by `total_len` just above.
        let crc_at = (frame_end - 4) as usize;
        let payload = &data[payload_start as usize..crc_at];
        let crc = u32::from_le_bytes([
            data[crc_at],
            data[crc_at + 1],
            data[crc_at + 2],
            data[crc_at + 3],
        ]);
        if crc32fast::hash(payload) != crc {
            break;
        }
        ends.push(frame_end);
        cursor.set_position(frame_end);
    }
    ends
}

/// Whole frames of an open segment, as [`SegmentWriter::span_of`] names
/// them: `count` frames filling `[start, end)` of the file at `path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FrameSpan {
    pub(crate) path: PathBuf,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) count: usize,
}

/// Decode `count` consecutive frames filling `data` exactly.
///
/// Unlike [`read_frame_prefix`], any bad frame is an error: the caller asks
/// for frames it knows were written whole.
pub(crate) fn decode_frames(
    data: &[u8],
    count: usize,
    path: &Path,
) -> StorageResult<Vec<OplogEntry>> {
    let mut cursor = Cursor::new(data);
    let mut entries = Vec::with_capacity(count);
    for entry_idx in 0..count {
        let payload_len = decode_varint(&mut cursor)
            .map_err(|e| StorageError::Io(format!("varint at entry {entry_idx}: {e}")))?;
        let payload_start = cursor.position();
        let frame_end = payload_len
            .checked_add(4)
            .and_then(|n| payload_start.checked_add(n))
            .filter(|&end| end <= data.len() as u64)
            .ok_or_else(|| {
                StorageError::Io(format!(
                    "segment {path:?}: entry {entry_idx} claims {payload_len} bytes past the frames read"
                ))
            })?;
        // Bounded by `data.len()` just above.
        let payload = &data[payload_start as usize..(frame_end - 4) as usize];
        let crc_at = (frame_end - 4) as usize;
        let actual = u32::from_le_bytes([
            data[crc_at],
            data[crc_at + 1],
            data[crc_at + 2],
            data[crc_at + 3],
        ]);
        let expected = crc32fast::hash(payload);
        if expected != actual {
            return Err(StorageError::ChecksumMismatch {
                expected,
                actual,
                context: format!("entry {entry_idx} in {path:?}"),
            });
        }
        entries.push(
            OplogEntry::decode(payload).map_err(|e| StorageError::Serialization(e.to_string()))?,
        );
        cursor.set_position(frame_end);
    }
    if cursor.position() != data.len() as u64 {
        return Err(StorageError::Io(format!(
            "segment {path:?}: {} bytes after the last frame read",
            data.len() as u64 - cursor.position()
        )));
    }
    Ok(entries)
}

/// What a segment holds on disk, as [`SegmentWriter::inspect_tail`] read it
/// without changing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TailState {
    /// The segment carries a valid footer.
    Sealed,
    /// No valid footer; complete entries up to `last_index` end at byte `end`.
    Unsealed {
        /// The footer the complete entries make.
        footer: SegmentFooter,
        /// Offset just past the last complete entry.
        end: u64,
        /// Bytes after it, cut off when the segment is sealed.
        discarded_bytes: u64,
        /// Index of the last complete entry.
        last_index: u64,
    },
    /// No complete entry: a header and nothing after it, or a header that
    /// never reached the disk.
    Empty,
}

// ── SegmentWriter ─────────────────────────────────────────────────────────────

/// Writes entries to a new segment file.
///
/// Call [`SegmentWriter::create`] to open a new segment, [`append`](Self::append)
/// to write entries, and [`seal`](Self::seal) to write the footer and flush.
pub struct SegmentWriter {
    path: PathBuf,
    file: BufWriter<std::fs::File>,
    entry_count: u32,
    first_ts: u64,
    last_ts: u64,
    /// Total bytes written to the entries section.
    total_bytes: u64,
    /// `(index, file offset of its frame)` of every entry, ascending by
    /// index: a read of the live tail seeks straight to what it asks for.
    frames: Vec<(u64, u64)>,
    /// How an append is made durable.
    sync: SyncMethod,
    /// Handed out by [`Self::flush_to_os`]; the file is duplicated once per
    /// segment, not once per batch.
    sync_handle: Option<SyncHandle>,
    /// What the segment is charged on its endpoint's owned footprint, when
    /// the endpoint has a hard limit: each frame, and the footer the seal
    /// writes, is charged before it is written.
    charge: Option<std::sync::Arc<crate::engine::footprint::FileCharge>>,
    /// A write, flush or sync of this segment failed: what reached the file
    /// and what the buffer still holds are unknown, so nothing more is
    /// written to it and the log it belongs to stops.
    broken: bool,
    /// Every write from now on fails, as a full disk makes it.
    #[cfg(any(test, feature = "test-faults"))]
    fail_writes: bool,
}

/// Create `path`, which must not exist, for writing under `sync`.
fn create_file(path: &Path, sync: SyncMethod) -> std::io::Result<std::fs::File> {
    let file = open_new(path, sync)?;
    clear_copy_on_write(&file);
    Ok(file)
}

/// Turn copy-on-write off for a new, still empty segment where the file
/// system has it (btrfs). A log is appended and synced group by group; under
/// copy-on-write every sync also rewrites the extent and checksum metadata of
/// the blocks it touched, about a quarter more device writes per sync. The
/// segment carries a checksum on every frame, so the file system's own data
/// checksums, which copy-on-write keeps, guard nothing it lacks. The flag
/// takes effect only on a file without data, hence right at creation. A file
/// system without the flag refuses it, and the segment stays as it is: this
/// is a cost, never a condition of correctness.
fn clear_copy_on_write(file: &std::fs::File) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use rustix::fs::{IFlags, ioctl_getflags, ioctl_setflags};
        if let Ok(flags) = ioctl_getflags(file)
            && !flags.contains(IFlags::NOCOW)
        {
            // Refused where copy-on-write cannot be turned off (ext4, xfs,
            // tmpfs): nothing to clear there.
            if let Err(e) = ioctl_setflags(file, flags | IFlags::NOCOW) {
                tracing::debug!(error = %e, "segment keeps copy-on-write");
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = file;
}

/// [`create_file`] without the copy-on-write switch.
fn open_new(path: &Path, sync: SyncMethod) -> std::io::Result<std::fs::File> {
    if sync != SyncMethod::OpenDatasync {
        return std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path);
    }
    #[cfg(unix)]
    {
        use rustix::fs::{Mode, OFlags};
        let fd = rustix::fs::open(
            path,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::DSYNC | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o644),
        )?;
        Ok(std::fs::File::from(fd))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_WRITE_THROUGH (CreateFileW, Win32 API): writes go
        // through the cache to the medium before the call returns.
        const FILE_FLAG_WRITE_THROUGH: u32 = 0x8000_0000;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(FILE_FLAG_WRITE_THROUGH)
            .open(path)
    }
}

/// What makes a segment's written bytes durable, apart from the writer: a
/// log that syncs on another thread takes this under the append lock and
/// syncs after releasing it, so appends go on while the sync runs.
#[derive(Clone, Debug)]
pub struct SyncHandle {
    file: std::sync::Arc<std::fs::File>,
    sync: SyncMethod,
}

impl SyncHandle {
    /// A handle that syncs `file` under `sync`, for a log that owns its file
    /// outside a [`SegmentWriter`].
    pub fn new(file: std::fs::File, sync: SyncMethod) -> Self {
        Self {
            file: std::sync::Arc::new(file),
            sync,
        }
    }

    /// Make every byte written to the segment before this handle was taken
    /// durable under the segment's sync method.
    ///
    /// # Errors
    ///
    /// The sync fails.
    pub fn sync(&self) -> StorageResult<()> {
        sync_file(&self.file, self.sync).map_err(|e| StorageError::Io(format!("sync segment: {e}")))
    }
}

/// Milliseconds every segment sync of this process waits before it runs, as
/// a stalled disk makes it; zero waits nothing.
#[cfg(any(test, feature = "test-faults"))]
pub static SYNC_STALL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Milliseconds every segment sync of this process first spends writing to a
/// scratch file in the system's temporary directory, as a disk the process
/// shares with other writers makes it wait on real I/O; zero writes nothing.
/// Unlike [`SYNC_STALL_MS`], the wait is block I/O the kernel accounts as
/// such. It is a duration rather than an amount of I/O, so the stall lasts
/// as long on a fast disk as on a slow one.
#[cfg(any(test, feature = "test-faults"))]
pub static SYNC_STALL_IO_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`stall_on_disk_in`] the system's temporary directory.
#[cfg(any(test, feature = "test-faults"))]
fn stall_on_disk(stall: std::time::Duration) -> std::io::Result<()> {
    stall_on_disk_in(&std::env::temp_dir(), stall)
}

/// Write incompressible bytes to a scratch file of this process in `dir` for
/// `stall`, then sync them, so the caller waits on the disk that long.
///
/// The writes bypass the page cache where the file system allows it: a
/// buffered write is mostly a copy into memory on a fast disk, which keeps
/// the caller on a CPU rather than waiting on the device, and the stall it
/// makes then reads as work inside the process instead of a slow disk. They
/// cycle over the file's first 64 MiB, so a fast disk keeps writing for the
/// whole stall without filling up.
#[cfg(any(test, feature = "test-faults"))]
fn stall_on_disk_in(dir: &std::path::Path, stall: std::time::Duration) -> std::io::Result<()> {
    use std::io::Seek;
    const CHUNK: usize = 1 << 20;
    const WINDOW: u64 = 64 << 20;
    // Direct I/O needs the buffer, length and offset aligned to the
    // device's logical block; 4 KiB covers every common one.
    const ALIGN: usize = 4096;
    // One file per call: syncs of several segments may stall at once.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("coordinode-sync-stall-{}-{n}", std::process::id()));
    let until = std::time::Instant::now() + stall;
    let mut scratch = open_scratch(&path)?;
    // Incompressible, so a compressing file system writes all of it.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ u64::from(std::process::id());
    let mut buffer = vec![0_u8; CHUNK + ALIGN];
    let start = buffer.as_ptr().align_offset(ALIGN);
    let chunk = &mut buffer[start..start + CHUNK];
    for word in chunk.as_chunks_mut::<8>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *word = state.to_le_bytes();
    }
    let mut offset = 0_u64;
    while std::time::Instant::now() < until {
        if offset == WINDOW {
            scratch.rewind()?;
            offset = 0;
        }
        scratch.write_all(chunk)?;
        offset += CHUNK as u64;
    }
    scratch.sync_data()?;
    drop(scratch);
    std::fs::remove_file(&path)
}

/// The scratch file of [`stall_on_disk`], opened for direct I/O where the
/// file system supports it.
#[cfg(any(test, feature = "test-faults"))]
fn open_scratch(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let direct = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(rustix::fs::OFlags::DIRECT.bits() as i32)
            .open(path);
        match direct {
            // A file system without direct I/O (EINVAL) has no device under
            // it to stall; it is written through the cache instead.
            Err(e) if e.raw_os_error() == Some(rustix::io::Errno::INVAL.raw_os_error()) => {}
            opened => return opened,
        }
    }
    std::fs::File::create(path)
}

/// Make everything written to `file` durable under `sync`.
fn sync_file(file: &std::fs::File, sync: SyncMethod) -> std::io::Result<()> {
    #[cfg(any(test, feature = "test-faults"))]
    {
        let stall = SYNC_STALL_MS.load(std::sync::atomic::Ordering::Relaxed);
        let io_ms = SYNC_STALL_IO_MS.load(std::sync::atomic::Ordering::Relaxed);
        if stall > 0 || io_ms > 0 {
            // Counted, so a test sees the stall reach a sync and stop.
            metrics::counter!("coordinode_test_stalled_syncs_total").increment(1);
        }
        if stall > 0 {
            std::thread::sleep(std::time::Duration::from_millis(stall));
        }
        if io_ms > 0 {
            stall_on_disk(std::time::Duration::from_millis(io_ms))?;
        }
    }
    match sync {
        // Each write already went out with O_DSYNC / write-through.
        SyncMethod::OpenDatasync => Ok(()),
        // std reaches the medium: F_FULLFSYNC on Apple, fdatasync on Linux,
        // FlushFileBuffers on Windows.
        SyncMethod::Full => file.sync_data(),
        // F_BARRIERFSYNC on Apple, fdatasync elsewhere.
        SyncMethod::Barrier => {
            lsm_tree::fs::FsFile::sync_data_with(file, lsm_tree::fs::SyncMode::Barrier)
                .map_err(std::io::Error::from)
        }
        SyncMethod::Fsync => {
            // Apple's fsync(2) stops at the drive's cache; elsewhere the plain
            // call already reaches the medium, so it is the full one.
            #[cfg(target_vendor = "apple")]
            {
                rustix::fs::fsync(file).map_err(std::io::Error::from)
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                file.sync_data()
            }
        }
    }
}

impl SegmentWriter {
    /// Create a new segment file at `path` and write the 18-byte header;
    /// appends are made durable under `sync`.
    ///
    /// The file must not already exist (`create_new` semantics).
    pub fn create(
        path: &Path,
        shard_id: u32,
        first_index: u64,
        sync: SyncMethod,
    ) -> StorageResult<Self> {
        let file = create_file(path, sync)
            .map_err(|e| StorageError::Io(format!("create segment {:?}: {e}", path)))?;

        let mut w = BufWriter::new(file);
        write_header(&mut w, shard_id, first_index)
            .map_err(|e| StorageError::Io(format!("write header: {e}")))?;

        Ok(Self {
            path: path.to_path_buf(),
            file: w,
            entry_count: 0,
            first_ts: 0,
            last_ts: 0,
            total_bytes: 0,
            frames: Vec::new(),
            sync,
            sync_handle: None,
            charge: None,
            broken: false,
            #[cfg(any(test, feature = "test-faults"))]
            fail_writes: false,
        })
    }

    /// Whether a write, flush or sync of this segment failed. A refused
    /// append that wrote nothing (an index out of order, a value that does
    /// not encode, a charge the endpoint refused) leaves it whole.
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// Make every later write of this segment fail, as a full disk does.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn fail_writes(&mut self) {
        self.fail_writes = true;
    }

    /// The writes of an append or a seal, failing as injected; any failure
    /// marks the segment broken.
    fn write_bytes(&mut self, parts: &[&[u8]]) -> StorageResult<()> {
        #[cfg(any(test, feature = "test-faults"))]
        if self.fail_writes {
            self.broken = true;
            return Err(StorageError::Io(format!(
                "write segment {:?}: no space left on device (injected)",
                self.path
            )));
        }
        for part in parts {
            if let Err(e) = self.file.write_all(part) {
                self.broken = true;
                return Err(io_err(e));
            }
        }
        Ok(())
    }

    /// Flush the buffer to the kernel; a failure marks the segment broken.
    fn flush_buffer(&mut self) -> StorageResult<()> {
        #[cfg(any(test, feature = "test-faults"))]
        if self.fail_writes {
            self.broken = true;
            return Err(StorageError::Io(format!(
                "flush segment {:?}: no space left on device (injected)",
                self.path
            )));
        }
        self.file.flush().map_err(|e| {
            self.broken = true;
            StorageError::Io(format!("flush segment: {e}"))
        })
    }

    /// Charge this segment's growth to `charge` from here on.
    pub(crate) fn with_charge(
        mut self,
        charge: std::sync::Arc<crate::engine::footprint::FileCharge>,
    ) -> Self {
        self.charge = Some(charge);
        self
    }

    /// Create the segment at `path`, replacing a leftover from an interrupted
    /// write.
    ///
    /// A crash between creating a segment and durably recording its entries
    /// leaves a file that recovery does not count towards `last_log_id`. The
    /// log store then picks that same index again on the next append and
    /// [`create`](Self::create) refuses it, which wedged the database: every
    /// write failed with "File exists" until somebody deleted the file by
    /// hand. A leftover carrying no entries is exactly that, an empty header,
    /// and is replaced. One that carries entries is a real conflict and still
    /// refuses, so recovery never destroys durable data.
    pub fn create_or_replace_empty(
        path: &Path,
        shard_id: u32,
        first_index: u64,
        sync: SyncMethod,
    ) -> StorageResult<Self> {
        match Self::create(path, shard_id, first_index, sync) {
            Ok(writer) => return Ok(writer),
            // Anything other than a pre-existing file is a genuine I/O failure.
            Err(e) if !path.exists() => return Err(e),
            Err(_) => {}
        }

        // The segment was never sealed, so it has no footer to read a count
        // from; scan it directly. An unreadable prefix means nothing survived
        // the crash, which is the same as empty for our purposes.
        let salvaged = SegmentReader::scan_without_footer(path, shard_id).unwrap_or_default();
        if !salvaged.is_empty() {
            return Err(StorageError::Io(format!(
                "segment {:?} already exists and holds {} entries; refusing to \
                 replace it",
                path,
                salvaged.len()
            )));
        }

        std::fs::remove_file(path)
            .map_err(|e| StorageError::Io(format!("remove empty segment {:?}: {e}", path)))?;
        Self::create(path, shard_id, first_index, sync)
    }

    /// What a crash left of the segment at `path`, read without changing it.
    ///
    /// Entries are made durable one `fsync` at a time, and the footer is only
    /// written when a segment rotates, so a killed process leaves its active
    /// segment with acknowledged entries and no footer, possibly followed by a
    /// frame (or part of a footer) that was being written. Writes a disk lost
    /// after a failed `fsync` read as zeros, from where the loss starts: a
    /// header of zeros never reached the disk.
    ///
    /// Only a missing or invalid footer counts as a crash. A segment with a
    /// valid footer is [`TailState::Sealed`] even if an entry inside it is
    /// damaged: that is corruption, and cutting there would drop the entries
    /// after it.
    ///
    /// # Errors
    ///
    /// I/O failures, and a header that is not an oplog segment of `shard_id`
    /// in the supported format (not a crash leftover; refused rather than
    /// rewritten).
    pub fn inspect_tail(path: &Path, shard_id: u32) -> StorageResult<TailState> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;
        if has_valid_footer(&data) {
            return Ok(TailState::Sealed);
        }
        let Some(header_bytes) = data.get(..HEADER_SIZE as usize) else {
            return Ok(TailState::Empty);
        };
        if header_bytes.iter().all(|&b| b == 0) {
            return Ok(TailState::Empty);
        }

        let header = read_header(&mut Cursor::new(&data))?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }
        if header.shard_id != shard_id {
            return Err(StorageError::Io(format!(
                "segment {:?} belongs to shard {}, not {shard_id}",
                path, header.shard_id
            )));
        }

        let prefix = read_frame_prefix(&data);
        let Some(last) = prefix.entries.last() else {
            return Ok(TailState::Empty);
        };
        let entries = u32::try_from(prefix.entries.len()).map_err(|_| {
            StorageError::Io(format!(
                "segment {:?} holds more entries than a footer counts",
                path
            ))
        })?;
        Ok(TailState::Unsealed {
            footer: SegmentFooter {
                entry_count: entries,
                first_ts: prefix.first_ts,
                last_ts: prefix.last_ts,
                total_bytes: prefix.end - HEADER_SIZE,
            },
            end: prefix.end,
            discarded_bytes: data.len() as u64 - prefix.end,
            last_index: last.index,
        })
    }

    /// Writes a disk lost inside the sealed segment at `path`, read without
    /// changing it: `None` when every entry the footer counts reads whole.
    ///
    /// After a failed `fsync` the page cache can keep writes the disk never
    /// got, and a footer written afterwards can reach the disk while they do
    /// not: the segment then reads as zeros from the first lost entry, under a
    /// valid footer. That shows as a frame of zero length and zero checksum
    /// where the complete entries end, and is recovered as [`inspect_tail`] recovers a
    /// segment without a footer: the entries before it are kept, and the
    /// segment ends there. Anything else that stops the entries short of the
    /// footer (a checksum that does not hold over bytes that are not zero) is
    /// corruption, not a lost write, and is left for the reader to refuse.
    ///
    /// [`inspect_tail`]: Self::inspect_tail
    ///
    /// # Errors
    ///
    /// I/O failures, and a header that is not an oplog segment of `shard_id`
    /// in the supported format.
    pub fn inspect_lost_writes(path: &Path, shard_id: u32) -> StorageResult<Option<TailState>> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;
        let header = read_header(&mut Cursor::new(&data))?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }
        if header.shard_id != shard_id {
            return Err(StorageError::Io(format!(
                "segment {:?} belongs to shard {}, not {shard_id}",
                path, header.shard_id
            )));
        }
        let Some(footer_at) = data.len().checked_sub(FOOTER_SIZE as usize) else {
            return Ok(None);
        };
        let prefix = read_frame_prefix(&data[..footer_at]);
        let stop = usize::try_from(prefix.end).map_err(io_err)?;
        if stop >= footer_at || !data[stop..footer_at].starts_with(&LOST_FRAME) {
            return Ok(None);
        }
        let Some(last) = prefix.entries.last() else {
            return Ok(Some(TailState::Empty));
        };
        let entries = u32::try_from(prefix.entries.len()).map_err(|_| {
            StorageError::Io(format!(
                "segment {:?} holds more entries than a footer counts",
                path
            ))
        })?;
        Ok(Some(TailState::Unsealed {
            footer: SegmentFooter {
                entry_count: entries,
                first_ts: prefix.first_ts,
                last_ts: prefix.last_ts,
                total_bytes: prefix.end - HEADER_SIZE,
            },
            end: prefix.end,
            discarded_bytes: data.len() as u64 - prefix.end,
            last_index: last.index,
        }))
    }

    /// Seal the segment at `path` at its complete entries, as
    /// [`inspect_tail`](Self::inspect_tail) found them: cut off what follows
    /// `end` and write `footer`, so the segment reads like any other. Safe to
    /// repeat: a crash during it leaves a state inspected the same way again.
    ///
    /// The entries kept are written again before the sync. A segment left
    /// unsealed may be one whose last sync failed: the kernel then keeps its
    /// unwritten pages as if written, a later sync reports nothing, and a
    /// restart on the same kernel reads entries back that the disk never got
    /// (Linux `fsync(2)`, ERRORS, `EIO`). Rewriting dirties every page again,
    /// so the sync either makes them durable or fails, and the log never
    /// builds on entries only the page cache holds.
    ///
    /// # Errors
    ///
    /// I/O failures.
    pub fn seal_at(path: &Path, end: u64, footer: &SegmentFooter) -> StorageResult<()> {
        let kept = {
            let mut data = std::fs::read(path)
                .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;
            data.truncate(usize::try_from(end).map_err(io_err)?);
            data
        };
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| StorageError::Io(format!("open segment {:?}: {e}", path)))?;
        file.set_len(end)
            .map_err(|e| StorageError::Io(format!("truncate segment {:?}: {e}", path)))?;
        file.seek(SeekFrom::Start(0)).map_err(io_err)?;
        file.write_all(&kept)
            .map_err(|e| StorageError::Io(format!("rewrite segment {:?}: {e}", path)))?;
        #[cfg(test)]
        tests_support::REWRITTEN_BYTES.with(|bytes| bytes.set(bytes.get() + kept.len() as u64));
        file.seek(SeekFrom::Start(end)).map_err(io_err)?;
        write_footer(&mut file, footer)
            .map_err(|e| StorageError::Io(format!("write footer {:?}: {e}", path)))?;
        file.sync_data()
            .map_err(|e| StorageError::Io(format!("sync_data on recovery {:?}: {e}", path)))
    }

    /// Append one [`OplogEntry`] to the segment.
    ///
    /// Frame layout: `varint(payload_len) || msgpack_bytes || crc32_le(4B)`.
    ///
    /// # Errors
    ///
    /// An index not above the last one appended here (reads find entries by
    /// index), a serialization failure or an I/O failure.
    pub fn append(&mut self, entry: &OplogEntry) -> StorageResult<()> {
        if let Some(&(last, _)) = self.frames.last()
            && entry.index <= last
        {
            return Err(StorageError::Io(format!(
                "oplog entry {} appended after entry {last} in {:?}",
                entry.index, self.path
            )));
        }
        let payload = entry
            .encode()
            .map_err(|e| StorageError::Serialization(e.to_string()))?;

        let checksum = crc32fast::hash(&payload);

        let mut varint_buf = Vec::with_capacity(10);
        encode_varint(payload.len() as u64, &mut varint_buf);

        let frame_bytes = (varint_buf.len() + payload.len() + 4) as u64;
        if let Some(charge) = &self.charge {
            // The frame and the footer the seal adds after it, before either
            // is written: a refused append leaves the segment as it was, and
            // a seal never needs room it was not given.
            charge.charge_appending(HEADER_SIZE + self.total_bytes + frame_bytes + FOOTER_SIZE)?;
        }
        self.write_bytes(&[&varint_buf, &payload, &checksum.to_le_bytes()])?;

        self.frames
            .push((entry.index, HEADER_SIZE + self.total_bytes));
        self.total_bytes += frame_bytes;
        self.entry_count += 1;

        if self.entry_count == 1 {
            self.first_ts = entry.ts;
        }
        self.last_ts = entry.ts;

        Ok(())
    }

    /// Where the frames of entries with `index ∈ [from_index, to_index)` lie
    /// in this still-open segment, every one of them with the kernel, so
    /// another handle of the file reads them while the writer goes on
    /// appending; `None` when the segment holds none of them.
    ///
    /// Only the frames in range are named, so reading the live tail costs
    /// what it returns, not the size of the segment. A span reaching into the
    /// writer's buffer flushes it; one below it costs no call.
    ///
    /// # Errors
    ///
    /// The writer's buffer cannot be flushed; the segment is broken then.
    pub(crate) fn span_of(
        &mut self,
        from_index: u64,
        to_index: u64,
    ) -> StorageResult<Option<FrameSpan>> {
        let first = self
            .frames
            .partition_point(|&(index, _)| index < from_index);
        let last = self.frames.partition_point(|&(index, _)| index < to_index);
        if first >= last {
            return Ok(None);
        }
        let start = self.frames[first].1;
        let end = self
            .frames
            .get(last)
            .map_or(HEADER_SIZE + self.total_bytes, |&(_, offset)| offset);
        // The buffer holds the newest bytes written; the rest is with the
        // kernel already.
        let with_kernel = HEADER_SIZE + self.total_bytes - self.file.buffer().len() as u64;
        if end > with_kernel {
            self.flush_buffer()?;
        }
        Ok(Some(FrameSpan {
            path: self.path.clone(),
            start,
            end,
            count: last - first,
        }))
    }

    /// Index of the first entry written here, if any.
    pub fn first_entry_index(&self) -> Option<u64> {
        self.frames.first().map(|&(index, _)| index)
    }

    /// How this writer makes appends durable.
    #[cfg(test)]
    pub(crate) fn sync_method(&self) -> SyncMethod {
        self.sync
    }

    /// This segment's path, and the file length a power cut leaves when
    /// every entry from `index` on was never synced: the offset of the first
    /// such frame. `None` when the segment holds none of them.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn power_cut_at(&self, index: u64) -> Option<(PathBuf, u64)> {
        let first = self.frames.partition_point(|&(i, _)| i < index);
        self.frames
            .get(first)
            .map(|&(_, offset)| (self.path.clone(), offset))
    }

    /// This segment's path, and the file length a killed process leaves:
    /// what the writer handed to the operating system, without its buffer.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn kill_point(&self) -> (PathBuf, u64) {
        let logical = HEADER_SIZE + self.total_bytes;
        (self.path.clone(), logical - self.file.buffer().len() as u64)
    }

    /// Number of entries written so far.
    pub fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// What the segment is charged to, on an endpoint with a hard limit.
    pub(crate) fn charge(&self) -> Option<&std::sync::Arc<crate::engine::footprint::FileCharge>> {
        self.charge.as_ref()
    }

    /// Total bytes written to the entries section.
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// This segment's path and where its last whole entry ends in it, every
    /// byte before that handed to the operating system: a copy of the file
    /// up to that length holds every entry appended so far and nothing of a
    /// later one. Not synced.
    ///
    /// # Errors
    ///
    /// The flush of the writer's buffer fails.
    pub(crate) fn end_to_os(&mut self) -> StorageResult<(PathBuf, u64)> {
        self.flush_buffer()?;
        Ok((self.path.clone(), HEADER_SIZE + self.total_bytes))
    }

    /// Flush user-space buffer and fsync the active segment to storage.
    ///
    /// This is the "ONE fsync" in the write path:
    ///   `append(entry)` → `flush_and_sync()` → `io_completed(Ok(()))`
    ///
    /// After this call returns without error, the written entries are
    /// durable — a crash will not lose them. The footer is NOT written
    /// here; it is written during [`seal`](Self::seal) at rotation time.
    pub fn flush_and_sync(&mut self) -> StorageResult<()> {
        // Step 1: flush BufWriter's user-space buffer to the kernel buffer.
        self.flush_buffer()?;
        // Step 2: make the written bytes durable under the configured method.
        // A failed sync leaves unknown what reached the medium, and a later
        // one may succeed without it (the kernel drops the dirty pages): the
        // segment is broken from here.
        sync_file(self.file.get_ref(), self.sync).map_err(|e| {
            self.broken = true;
            StorageError::Io(format!("sync segment: {e}"))
        })?;
        self.settle_charge();
        Ok(())
    }

    /// Bring the segment's charge to what the file system allocated to it:
    /// the allowance charged ahead of the appends is given back, an
    /// allocation past it kept.
    fn settle_charge(&self) {
        if let Some(charge) = &self.charge
            && let Some(allocated) = crate::engine::footprint::allocated_at(&self.path)
        {
            charge.settle(allocated);
        }
    }

    /// Hand everything appended so far to the kernel and return the handle
    /// that makes it durable: [`flush_and_sync`](Self::flush_and_sync) split
    /// in two, so the sync can run without holding this writer.
    ///
    /// # Errors
    ///
    /// The flush fails, or the file cannot be duplicated for the handle.
    pub fn flush_to_os(&mut self) -> StorageResult<SyncHandle> {
        self.flush_buffer()?;
        // What the kernel allocated past the allowance is counted at once.
        if let Some(charge) = &self.charge
            && let Some(allocated) = crate::engine::footprint::allocated_at(&self.path)
        {
            charge.observe(allocated);
        }
        if let Some(handle) = &self.sync_handle {
            return Ok(handle.clone());
        }
        let file = self
            .file
            .get_ref()
            .try_clone()
            .map_err(|e| StorageError::Io(format!("duplicate segment {:?}: {e}", self.path)))?;
        let handle = SyncHandle {
            file: std::sync::Arc::new(file),
            sync: self.sync,
        };
        Ok(self.sync_handle.insert(handle).clone())
    }

    /// Write the 32-byte footer and hand it to the kernel.
    fn write_footer_out(&mut self) -> StorageResult<()> {
        let footer = SegmentFooter {
            entry_count: self.entry_count,
            first_ts: self.first_ts,
            last_ts: self.last_ts,
            total_bytes: self.total_bytes,
        };
        #[cfg(any(test, feature = "test-faults"))]
        if self.fail_writes {
            return Err(StorageError::Io(format!(
                "write footer of {:?}: no space left on device (injected)",
                self.path
            )));
        }
        write_footer(&mut self.file, &footer)
            .map_err(|e| StorageError::Io(format!("write footer: {e}")))?;
        self.flush_buffer()
    }

    /// Seal the segment of a log that closes with every entry it
    /// acknowledged synced already: the footer goes to the kernel without a
    /// sync of its own. A crash that loses it leaves a segment the open cuts
    /// back to its complete entries and seals again; a rotation, which lists
    /// the segment as sealed at once, syncs it ([`Self::seal`]).
    pub(crate) fn seal_at_close(mut self) -> StorageResult<()> {
        self.write_footer_out()?;
        self.settle_charge();
        Ok(())
    }

    /// Seal the segment: write the 32-byte footer, flush, and fsync.
    ///
    /// Returns the path of the sealed file.
    pub fn seal(mut self) -> StorageResult<PathBuf> {
        self.write_footer_out()?;
        // Also sync on seal — the footer must be durable before we remove
        // the active-writer reference and add the path to sealed[].
        sync_file(self.file.get_ref(), self.sync)
            .map_err(|e| StorageError::Io(format!("sync on seal: {e}")))?;
        self.settle_charge();
        Ok(self.path)
    }
}

// ── SegmentReader ─────────────────────────────────────────────────────────────

/// Reads and validates a sealed segment file.
///
/// On [`open`](Self::open), the entire file is read into memory, all entry
/// crc32 checksums are verified, and the footer checksum is verified.
/// Segments are at most `oplog_segment_max_bytes` (default 64 MB), making
/// in-memory loading practical.
#[derive(Debug)]
pub struct SegmentReader {
    /// Decoded segment header.
    pub header: SegmentHeader,
    /// Decoded segment footer.
    pub footer: SegmentFooter,
    entries: Vec<OplogEntry>,
}

impl SegmentReader {
    /// Open, fully validate, and load all entries from a sealed segment.
    pub fn open(path: &Path) -> StorageResult<Self> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;
        Self::from_bytes(&data, path)
    }

    /// Validate and load all entries from `data`, the whole of the sealed
    /// segment at `path` as read.
    pub(crate) fn from_bytes(data: &[u8], path: &Path) -> StorageResult<Self> {
        let total_len = data.len() as u64;
        let min_len = HEADER_SIZE + FOOTER_SIZE;
        if total_len < min_len {
            return Err(StorageError::Io(format!(
                "segment {:?} too short: {} bytes (minimum {})",
                path, total_len, min_len
            )));
        }

        let mut cursor = Cursor::new(data);

        // Validate header
        let header = read_header(&mut cursor)?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }

        // Validate footer (at end of file)
        cursor
            .seek(SeekFrom::End(-(FOOTER_SIZE as i64)))
            .map_err(io_err)?;
        let footer = read_footer(&mut cursor)?;

        // Parse entries section
        cursor.set_position(HEADER_SIZE);
        let entries_end = total_len - FOOTER_SIZE;

        let mut entries = Vec::with_capacity(footer.entry_count as usize);
        for entry_idx in 0..footer.entry_count {
            let pos = cursor.position();
            if pos >= entries_end {
                return Err(StorageError::Io(format!(
                    "segment {:?}: premature end of data at entry {entry_idx} (pos={pos}, entries_end={entries_end})",
                    path
                )));
            }

            let payload_len = decode_varint(&mut cursor)
                .map_err(|e| StorageError::Io(format!("varint at entry {entry_idx}: {e}")))?
                as usize;

            let remaining = (entries_end - cursor.position()) as usize;
            if remaining < payload_len + 4 {
                return Err(StorageError::Io(format!(
                    "segment {:?}: entry {entry_idx} claims {payload_len} bytes but only {remaining} remain",
                    path
                )));
            }

            // Read msgpack payload
            let mut payload = vec![0u8; payload_len];
            cursor
                .read_exact(&mut payload)
                .map_err(|e| StorageError::Io(format!("payload at entry {entry_idx}: {e}")))?;

            // Read and verify crc32
            let mut crc_buf = [0u8; 4];
            cursor
                .read_exact(&mut crc_buf)
                .map_err(|e| StorageError::Io(format!("crc32 at entry {entry_idx}: {e}")))?;

            let expected = crc32fast::hash(&payload);
            let actual = u32::from_le_bytes(crc_buf);
            if expected != actual {
                return Err(StorageError::ChecksumMismatch {
                    expected,
                    actual,
                    context: format!("entry {entry_idx} in {:?}", path),
                });
            }

            let entry = OplogEntry::decode(&payload)
                .map_err(|e| StorageError::Serialization(e.to_string()))?;
            entries.push(entry);
        }

        Ok(Self {
            header,
            footer,
            entries,
        })
    }

    /// Open a segment that has NOT been sealed yet (no footer) and load
    /// every complete entry from it.
    ///
    /// The per-entry framing (`varint(len) || payload || crc32`) makes a
    /// prefix read safe: parsing stops at the first incomplete or
    /// corrupt frame, which on an actively written segment is simply the
    /// entry the writer has not finished flushing. Live oplog consumers
    /// (index maintenance, CDC) use this to tail the ACTIVE segment
    /// instead of waiting up to a full rotation for it to seal.
    ///
    /// The returned reader carries a synthesized footer describing the
    /// complete prefix; callers must treat the segment as still growing
    /// and re-read it for new entries.
    pub fn open_active(path: &Path) -> StorageResult<Self> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;

        let total_len = data.len() as u64;
        if total_len < HEADER_SIZE {
            return Err(StorageError::Io(format!(
                "segment {:?} too short for a header: {} bytes",
                path, total_len
            )));
        }

        let header = read_header(&mut Cursor::new(&data))?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }

        // The writer may be mid-flush: the prefix stops at its unfinished frame.
        let prefix = read_frame_prefix(&data);
        let footer = SegmentFooter {
            entry_count: prefix.entries.len() as u32,
            first_ts: prefix.first_ts,
            last_ts: prefix.last_ts,
            total_bytes: prefix.end,
        };
        Ok(Self {
            header,
            footer,
            entries: prefix.entries,
        })
    }

    /// The complete entries of the unsealed segment at `path` that end at
    /// `end`, as recovery found them ([`SegmentWriter::inspect_tail`]): what
    /// it keeps when it seals the segment there, read without sealing it.
    ///
    /// # Errors
    ///
    /// The file cannot be read, is shorter than `end`, or its header is of
    /// another format.
    pub(crate) fn complete_prefix(path: &Path, end: u64) -> StorageResult<Vec<OplogEntry>> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;
        let end = usize::try_from(end)
            .ok()
            .filter(|&end| end <= data.len() && end as u64 >= HEADER_SIZE)
            .ok_or_else(|| {
                StorageError::Io(format!(
                    "segment {:?} holds {} bytes, short of its complete entries' end {end}",
                    path,
                    data.len()
                ))
            })?;
        let header = read_header(&mut Cursor::new(&data))?;
        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }
        let prefix = read_frame_prefix(&data[..end]);
        if prefix.end != end as u64 {
            return Err(StorageError::Io(format!(
                "segment {:?}: its entries stop at {} before their end {end}",
                path, prefix.end
            )));
        }
        Ok(prefix.entries)
    }

    /// All entries in this segment in order.
    pub fn entries(&self) -> &[OplogEntry] {
        &self.entries
    }

    /// Consume the reader and return the entries.
    pub fn into_entries(self) -> Vec<OplogEntry> {
        self.entries
    }

    /// Best-effort forward scan of a segment file that may lack a valid footer.
    ///
    /// Used during crash recovery: after an unclean shutdown the active segment
    /// was fsynced but never sealed (no footer written).  [`open`](Self::open)
    /// would fail because the footer is missing, so this method performs a raw
    /// forward scan and stops at the first parse or checksum error.
    ///
    /// Only entries whose CRC32 matches are returned; any trailing partial
    /// write is silently discarded — it was not durable.
    ///
    /// Returns an error only for I/O failures (file unreadable, wrong magic,
    /// unsupported version, wrong `shard_id`).  An empty `Vec` is returned for
    /// a segment that contains no valid entries (e.g., only a header).
    pub fn scan_without_footer(path: &Path, shard_id: u32) -> StorageResult<Vec<OplogEntry>> {
        let data = std::fs::read(path)
            .map_err(|e| StorageError::Io(format!("read segment {:?}: {e}", path)))?;

        if (data.len() as u64) < HEADER_SIZE {
            // File is too short even for the header — treat as empty.
            return Ok(Vec::new());
        }

        let header = read_header(&mut Cursor::new(&data))?;

        if header.version != FORMAT_VERSION {
            return Err(StorageError::Io(format!(
                "unsupported oplog version {} in {:?}",
                header.version, path
            )));
        }
        if header.shard_id != shard_id {
            return Ok(Vec::new());
        }

        // The first incomplete or failing frame marks the end of durable data.
        Ok(read_frame_prefix(&data).entries)
    }
}

/// What tests observe of a recovery's writes.
#[cfg(test)]
pub(crate) mod tests_support {
    std::thread_local! {
        /// Bytes [`super::SegmentWriter::seal_at`] wrote again on this thread.
        pub(crate) static REWRITTEN_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
