//! The bytes a sought value is claimed by.

use alloc::string::String;
use alloc::vec::Vec;

use crate::graph::types::{GeoValue, Value};
use crate::schema::members::{below, ends_here, through};

/// Append the key of `value`: two values of one key are equal, when the lists
/// of a document at the paths `unordered`, each the fields leading to it, hold
/// unordered members and every other list is one by position. It is no longer
/// than the value held, and no key is the beginning of another.
pub(super) fn append_value(value: &Value, unordered: &[&[String]], out: &mut Vec<u8>) {
    match value {
        Value::Null => out.push(0),
        Value::Bool(b) => out.extend_from_slice(&[1, u8::from(*b)]),
        Value::Int(n) => {
            out.push(2);
            out.extend_from_slice(&n.to_be_bytes());
        }
        Value::Float(f) => {
            out.push(3);
            append_float_bits(*f, out);
        }
        Value::String(s) => {
            out.push(4);
            append_bytes(s.as_bytes(), out);
        }
        Value::Timestamp(t) => {
            out.push(5);
            out.extend_from_slice(&t.to_be_bytes());
        }
        Value::Blob(b) => {
            out.push(6);
            append_bytes(b, out);
        }
        Value::Binary(b) => {
            out.push(7);
            append_bytes(b, out);
        }
        Value::Vector(_) | Value::MultiVector(_) | Value::Geo(_) | Value::Path(_) => {
            append_opaque(value, out);
        }
        Value::Map(_) | Value::Array(_) | Value::Document(_) => {
            out.push(12);
            if let Some(document) = value.document_content() {
                append_document(&document, unordered, out);
            }
        }
    }
}

/// Append the key of a vector, a point or a path: its kind and its content.
fn append_opaque(value: &Value, out: &mut Vec<u8>) {
    let append_vector = |vector: &[f32], out: &mut Vec<u8>| {
        append_len(vector.len(), out);
        for &f in vector {
            // Zeros of either sign are equal.
            let bits = if f == 0.0 { 0 } else { f.to_bits() };
            out.extend_from_slice(&bits.to_be_bytes());
        }
    };
    match value {
        Value::Vector(vector) => {
            out.push(8);
            append_vector(vector, out);
        }
        Value::MultiVector(rows) => {
            out.push(9);
            append_len(rows.len(), out);
            rows.iter().for_each(|row| append_vector(row, out));
        }
        Value::Geo(GeoValue::Point { lat, lon }) => {
            out.push(10);
            append_float_bits(*lat, out);
            append_float_bits(*lon, out);
        }
        Value::Path(path) => {
            out.push(11);
            append_len(path.nodes.len(), out);
            for node in &path.nodes {
                out.extend_from_slice(&node.to_be_bytes());
            }
            append_len(path.rels.len(), out);
            for rel in &path.rels {
                append_bytes(rel.edge_type.as_bytes(), out);
                out.extend_from_slice(&rel.source.to_be_bytes());
                out.extend_from_slice(&rel.target.to_be_bytes());
                let identity = rel.discriminator.as_ref().unwrap_or(&Value::Null);
                append_value(identity, &[], out);
            }
        }
        _ => {}
    }
}

/// Append the key of a document, by the rules documents compare under
/// ([`crate::schema::members::same_document`]): a number is the value it
/// represents, a map its fields by name.
fn append_document(value: &rmpv::Value, unordered: &[&[String]], out: &mut Vec<u8>) {
    use rmpv::Value as Doc;
    let encoded = |value: &Doc, unordered: &[&[String]]| {
        let mut key = Vec::new();
        append_document(value, unordered, &mut key);
        key
    };
    match value {
        Doc::Nil => out.push(0),
        Doc::Boolean(b) => out.extend_from_slice(&[1, u8::from(*b)]),
        Doc::Integer(n) => {
            let whole = n
                .as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from));
            append_whole(whole.unwrap_or_default(), out);
        }
        Doc::F32(f) => append_number(f64::from(*f), out),
        Doc::F64(f) => append_number(*f, out),
        Doc::String(s) => {
            out.push(5);
            append_bytes(s.as_bytes(), out);
        }
        Doc::Binary(b) => {
            out.push(6);
            append_bytes(b, out);
        }
        Doc::Array(items) => {
            out.push(7);
            append_len(items.len(), out);
            let inner = below(unordered);
            if ends_here(unordered) {
                let mut items: Vec<Vec<u8>> = items.iter().map(|i| encoded(i, &inner)).collect();
                items.sort_unstable();
                items.iter().for_each(|item| out.extend_from_slice(item));
            } else {
                items.iter().for_each(|i| append_document(i, &inner, out));
            }
        }
        Doc::Map(fields) => {
            let mut fields: Vec<(Vec<u8>, Vec<u8>)> = fields
                .iter()
                .map(|(name, value)| {
                    let within = through(unordered, name);
                    (encoded(name, unordered), encoded(value, &within))
                })
                .collect();
            fields.sort_unstable();
            out.push(8);
            append_len(fields.len(), out);
            for (name, value) in &fields {
                out.extend_from_slice(name);
                out.extend_from_slice(value);
            }
        }
        Doc::Ext(kind, body) => {
            out.push(9);
            out.push(*kind as u8);
            append_bytes(body, out);
        }
    }
}

/// A float by its bits, both zeros alike.
fn append_float_bits(f: f64, out: &mut Vec<u8>) {
    let bits = if f == 0.0 { 0 } else { f.to_bits() };
    out.extend_from_slice(&bits.to_be_bytes());
}

/// A number of a document that is whole.
fn append_whole(whole: i128, out: &mut Vec<u8>) {
    out.push(2);
    out.extend_from_slice(&whole.to_be_bytes());
}

/// The integer `f` equals, when it equals one a document can hold.
pub(super) fn whole(f: f64) -> Option<i128> {
    // The integers a document holds, exact as floats; the upper end is one
    // past the last.
    const WHOLE: core::ops::Range<f64> = -9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0;
    (WHOLE.contains(&f) && f % 1.0 == 0.0).then_some(f as i128)
}

/// A float of a document: the integer it equals, when it equals one a
/// document can hold; every NaN alike.
fn append_number(f: f64, out: &mut Vec<u8>) {
    if f.is_nan() {
        out.push(3);
    } else if let Some(whole) = whole(f) {
        append_whole(whole, out);
    } else {
        out.push(4);
        out.extend_from_slice(&f.to_bits().to_be_bytes());
    }
}

/// What [`append_len`] writes.
pub(super) const LEN_BYTES: usize = size_of::<u64>();

pub(super) fn append_len(len: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&(len as u64).to_be_bytes());
}

pub(super) fn append_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    append_len(bytes.len(), out);
    out.extend_from_slice(bytes);
}
