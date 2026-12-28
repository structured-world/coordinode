use std::io::{self, Read as _};

use super::ChunkReader;

/// A reader of `chunks`, their sender gone, said to be `len` bytes.
fn reader(chunks: &[&[u8]], len: u64) -> ChunkReader {
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    for chunk in chunks {
        tx.try_send(chunk.to_vec()).expect("room");
    }
    ChunkReader::new(rx, len)
}

/// The bytes said to come are read across chunks, empty ones among them, and
/// the stream ends there without waiting for its sender.
#[test]
fn a_stream_ends_after_its_bytes() {
    let mut read = Vec::new();
    let mut whole = reader(&[b"abc", b"", b"de"], 5);
    whole.read_to_end(&mut read).expect("read");
    assert_eq!(read, b"abcde");

    let (_tx, rx) = tokio::sync::mpsc::channel(1);
    assert_eq!(ChunkReader::new(rx, 0).read(&mut [0; 1]).expect("read"), 0);
}

/// A sender that goes before the last byte ends the read with an error: taken
/// for the end, a transfer given up read as one that arrived.
#[test]
fn a_stream_cut_short_is_an_error() {
    let mut read = Vec::new();
    let err = reader(&[b"abc"], 5)
        .read_to_end(&mut read)
        .expect_err("two bytes short");
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    assert!(err.to_string().contains("2 bytes short"), "{err}");
}
