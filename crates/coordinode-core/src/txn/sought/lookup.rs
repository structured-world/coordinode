//! The hash a value is looked up by, taken from the value as it stands: a
//! large one that is not the one sought is not copied to be told from it.

use core::hash::Hasher;

use rustc_hash::FxHasher;

use crate::budget::{Meter, in_batches};
use crate::graph::types::{GeoValue, PathValue, Value};

const NIL: u8 = 0;
const BOOL: u8 = 1;
const INT: u8 = 2;
const FLOAT: u8 = 3;
const STRING: u8 = 4;
const TIMESTAMP: u8 = 5;
const BLOB: u8 = 6;
const BINARY: u8 = 7;
const VECTOR: u8 = 8;
const MULTI_VECTOR: u8 = 9;
const GEO: u8 = 10;
const PATH: u8 = 11;
const DOCUMENT: u8 = 12;
const LIST: u8 = 13;
const MAP: u8 = 14;
const EXTENSION: u8 = 15;

/// The hash of `value`: values equal under any definition have one, others
/// may too. Lists are hashed without their order, since a definition may
/// declare them unordered, and vectors, points and paths by their kind alone.
/// Each value inside a document, a list or a map is a unit of work of
/// `meter`; any other value counts for nothing.
pub(super) fn hash_of<M: Meter>(value: &Value, meter: &mut M) -> Result<u64, M::Stop> {
    Ok(match value {
        Value::Null => of_bytes(NIL, &[]),
        Value::Bool(b) => of_numbers(BOOL, &[u64::from(*b)]),
        Value::Int(n) => of_bytes(INT, &n.to_be_bytes()),
        Value::Float(f) => of_float(*f),
        Value::String(s) => of_bytes(STRING, s.as_bytes()),
        Value::Timestamp(t) => of_bytes(TIMESTAMP, &t.to_be_bytes()),
        Value::Blob(b) => of_bytes(BLOB, b),
        Value::Binary(b) => of_bytes(BINARY, b),
        Value::Vector(_) => of_bytes(VECTOR, &[]),
        Value::MultiVector(_) => of_bytes(MULTI_VECTOR, &[]),
        Value::Geo(_) => of_bytes(GEO, &[]),
        Value::Path(_) => of_bytes(PATH, &[]),
        Value::Map(_) | Value::Array(_) | Value::Document(_) => {
            of_numbers(DOCUMENT, &[of_content(value, meter)?])
        }
    })
}

/// The hash of what `before` is of, and then of what `next` is.
pub(super) fn joined(before: u64, next: u64) -> u64 {
    of_numbers(LIST, &[before, next])
}

/// `value` as the document [`Value::to_rmpv`] makes of it.
fn of_content<M: Meter>(value: &Value, meter: &mut M) -> Result<u64, M::Stop> {
    meter.work(1)?;
    Ok(match value {
        Value::Null => of_bytes(NIL, &[]),
        Value::Bool(b) => of_numbers(BOOL, &[u64::from(*b)]),
        Value::Int(n) | Value::Timestamp(n) => of_whole(i128::from(*n)),
        Value::Float(f) => of_number(*f),
        Value::String(s) => of_bytes(STRING, s.as_bytes()),
        Value::Blob(b) | Value::Binary(b) => of_bytes(BINARY, b),
        Value::Vector(vector) => of_vector(vector, meter)?,
        Value::MultiVector(rows) => {
            let mut list = Members::default();
            for row in rows {
                // Counted beside its numbers: it may have none.
                meter.work(1)?;
                list.add(of_vector(row, meter)?);
            }
            list.of_list()
        }
        Value::Array(items) => {
            let mut list = Members::default();
            for item in items {
                list.add(of_content(item, meter)?);
            }
            list.of_list()
        }
        Value::Map(fields) => {
            let mut map = Members::default();
            for (name, value) in fields {
                map.add_field(of_name(name), of_content(value, meter)?);
            }
            map.of_map()
        }
        Value::Geo(GeoValue::Point { lat, lon }) => {
            let mut map = Members::default();
            map.add_field(of_name("latitude"), of_number(*lat));
            map.add_field(of_name("longitude"), of_number(*lon));
            map.of_map()
        }
        Value::Path(path) => of_path(path, meter)?,
        Value::Document(document) => of_document(document, meter)?,
    })
}

/// A document, by the rules documents compare under
/// ([`crate::schema::members::same_document`]): a number is the value it
/// represents, a map its fields by name.
fn of_document<M: Meter>(document: &rmpv::Value, meter: &mut M) -> Result<u64, M::Stop> {
    use rmpv::Value as Doc;
    meter.work(1)?;
    Ok(match document {
        Doc::Nil => of_bytes(NIL, &[]),
        Doc::Boolean(b) => of_numbers(BOOL, &[u64::from(*b)]),
        Doc::Integer(n) => {
            let whole = n
                .as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from));
            of_whole(whole.unwrap_or_default())
        }
        Doc::F32(f) => of_number(f64::from(*f)),
        Doc::F64(f) => of_number(*f),
        Doc::String(s) => of_bytes(STRING, s.as_bytes()),
        Doc::Binary(b) => of_bytes(BINARY, b),
        Doc::Array(items) => {
            let mut list = Members::default();
            for item in items {
                list.add(of_document(item, meter)?);
            }
            list.of_list()
        }
        Doc::Map(fields) => {
            let mut map = Members::default();
            for (name, value) in fields {
                map.add_field(of_document(name, meter)?, of_document(value, meter)?);
            }
            map.of_map()
        }
        Doc::Ext(kind, body) => of_numbers(EXTENSION, &[*kind as u64, of_bytes(BINARY, body)]),
    })
}

fn of_path<M: Meter>(path: &PathValue, meter: &mut M) -> Result<u64, M::Stop> {
    let id = |id: u64| of_whole(i128::from(id));
    let mut nodes = Members::default();
    in_batches(&path.nodes, meter, |part| {
        part.iter().for_each(|&node| nodes.add(id(node)));
    })?;
    let mut rels = Members::default();
    for rel in &path.rels {
        meter.work(1)?;
        let mut fields = Members::default();
        fields.add_field(of_name("type"), of_bytes(STRING, rel.edge_type.as_bytes()));
        fields.add_field(of_name("source"), id(rel.source));
        fields.add_field(of_name("target"), id(rel.target));
        if let Some(told_by) = &rel.discriminator {
            fields.add_field(of_name("discriminator"), of_content(told_by, meter)?);
        }
        rels.add(fields.of_map());
    }
    let mut map = Members::default();
    map.add_field(of_name("nodes"), nodes.of_list());
    map.add_field(of_name("rels"), rels.of_list());
    Ok(map.of_map())
}

fn of_vector<M: Meter>(vector: &[f32], meter: &mut M) -> Result<u64, M::Stop> {
    let mut list = Members::default();
    in_batches(vector, meter, |part| {
        part.iter().for_each(|&f| list.add(of_number(f64::from(f))));
    })?;
    Ok(list.of_list())
}

/// The members of a list or the fields of a map, in any order: their sum is
/// the same in each.
#[derive(Default)]
struct Members {
    count: u64,
    sum: u64,
}

impl Members {
    fn add(&mut self, member: u64) {
        self.count += 1;
        self.sum = self.sum.wrapping_add(member);
    }

    fn add_field(&mut self, name: u64, value: u64) {
        self.add(of_numbers(MAP, &[name, value]));
    }

    fn of_list(&self) -> u64 {
        of_numbers(LIST, &[self.count, self.sum])
    }

    fn of_map(&self) -> u64 {
        of_numbers(MAP, &[self.count, self.sum, 0])
    }
}

fn of_name(name: &str) -> u64 {
    of_bytes(STRING, name.as_bytes())
}

/// A float by its bits, both zeros alike.
fn of_float(f: f64) -> u64 {
    of_numbers(FLOAT, &[if f == 0.0 { 0 } else { f.to_bits() }])
}

/// A number of a document that is whole.
fn of_whole(whole: i128) -> u64 {
    of_bytes(INT, &whole.to_be_bytes())
}

/// A float of a document: the integer it equals, when it equals one a
/// document can hold; every NaN alike.
fn of_number(f: f64) -> u64 {
    match super::key::whole(f) {
        Some(whole) => of_whole(whole),
        None if f.is_nan() => of_bytes(FLOAT, &[]),
        None => of_float(f),
    }
}

fn of_bytes(kind: u8, bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write_u8(kind);
    hasher.write(bytes);
    hasher.finish()
}

fn of_numbers(kind: u8, numbers: &[u64]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write_u8(kind);
    numbers.iter().for_each(|&n| hasher.write_u64(n));
    hasher.finish()
}
