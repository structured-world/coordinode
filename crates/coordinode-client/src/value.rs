//! Client-side value type and proto conversion.

use std::collections::HashMap;

use crate::Row;
use crate::error::ClientError;
use crate::proto::common::{PropertyValue, property_value};

/// A typed property value returned by a Cypher query.
///
/// This is a client-side mirror of the server's `coordinode_core::graph::types::Value`
/// and the proto `PropertyValue`. It avoids pulling internal server crates into
/// client builds.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// SQL NULL / absence of value.
    Null,
    /// Boolean.
    Bool(bool),
    /// 64-bit signed integer.
    Int(i64),
    /// 64-bit float.
    Float(f64),
    /// UTF-8 string.
    String(String),
    /// An instant: microseconds since the Unix epoch, negative before 1970.
    Timestamp(i64),
    /// Opaque bytes: a BINARY value, whatever the bytes contain. Bytes that
    /// happen to be valid MessagePack are still BINARY; a document is
    /// [`Value::Document`].
    Bytes(Vec<u8>),
    /// A DOCUMENT: one nested value as the database stores it, a map, an
    /// array or a scalar, keeping what the other variants cannot (nested
    /// binary, unsigned integers above `i64::MAX`, array order). Read back,
    /// it is the same document; sent as a parameter, it is written as one.
    Document(rmpv::Value),
    /// Dense float vector (used in vector search).
    Vector(Vec<f32>),
    /// Homogeneous list.
    List(Vec<Value>),
    /// String-keyed map.
    Map(HashMap<String, Value>),
    /// Several equal-width vectors describing one item, as late-interaction
    /// retrieval models produce. Distinct from a [`Value::List`] of
    /// [`Value::Vector`], which is merely an array that happens to hold
    /// vectors.
    MultiVector(Vec<Vec<f32>>),
    /// A traversal result: the alternating node and relationship sequence of
    /// `shortestPath(...)` or a variable-length match.
    Path(Path),
}

/// A graph path, as returned by a traversal.
///
/// `rels` has one fewer entry than `nodes` on a non-empty path, and the n-th
/// hop connects `nodes[n]` to `nodes[n + 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// Node ids along the path, start to end.
    pub nodes: Vec<u64>,
    /// Relationship hops, in the same order.
    pub rels: Vec<PathRel>,
}

/// One relationship hop of a [`Path`]: which stored relationship it crossed.
/// Its properties are not carried. A type declared `DISCRIMINATED BY` keeps
/// several relationships between one pair, so naming one takes the
/// discriminator beside the type and the endpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct PathRel {
    /// Relationship type.
    pub edge_type: String,
    /// Source node id.
    pub source: u64,
    /// Target node id.
    pub target: u64,
    /// The value of the relationship's discriminating property, in that
    /// property's type. `None` when its type declares no discriminator of its
    /// own; an empty value is `Some`.
    pub discriminator: Option<Value>,
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Null => write!(f, "null"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(i) => write!(f, "{i}"),
            Value::Float(v) => write!(f, "{v}"),
            Value::String(s) => write!(f, "{s}"),
            Value::Timestamp(us) => write_utc(f, *us),
            Value::Bytes(b) => write!(f, "<bytes:{}>", b.len()),
            Value::Document(d) => write!(f, "{d}"),
            Value::Vector(v) => write!(f, "<vec:{}>", v.len()),
            Value::List(l) => {
                write!(f, "[")?;
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v}")?;
                }
                write!(f, "]")
            }
            Value::Map(m) => {
                write!(f, "{{")?;
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                write!(f, "}}")
            }
            Value::MultiVector(rows) => {
                let width = rows.first().map_or(0, Vec::len);
                write!(f, "<multivec:{}x{}>", rows.len(), width)
            }
            Value::Path(p) => write!(f, "<path:{} hops>", p.rels.len()),
        }
    }
}

/// Write epoch microseconds as an RFC 3339 UTC instant with microsecond
/// fraction. A year outside 0000..=9999 is written with an explicit sign, the
/// ISO 8601 expanded form, since RFC 3339 has no spelling for it.
fn write_utc(f: &mut std::fmt::Formatter<'_>, us: i64) -> std::fmt::Result {
    const US_PER_DAY: i64 = 86_400_000_000;
    let days = us.div_euclid(US_PER_DAY);
    let in_day = us.rem_euclid(US_PER_DAY);
    // Civil date from days since 1970-01-01, proleptic Gregorian (Howard
    // Hinnant, "chrono-Compatible Low-Level Date Algorithms"). |days| is at
    // most about 1.1e8, so none of the products below overflow.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    if (0..=9_999).contains(&year) {
        write!(f, "{year:04}")?;
    } else {
        write!(f, "{year:+}")?;
    }
    let secs = in_day / 1_000_000;
    write!(
        f,
        "-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}Z",
        secs / 3_600,
        secs / 60 % 60,
        secs % 60,
        in_day % 1_000_000
    )
}

/// The node version a query returned in `column` as `recordVersion(n)`: the
/// number [`Expect::version`](crate::Expect::version) takes, so a commit can
/// hold to the very state the row shows. `None` for a node that is NULL in
/// this row, as an `OPTIONAL MATCH` without a match leaves it.
///
/// ```
/// use coordinode_client::{Row, Value, record_version};
///
/// let row = Row::from([
///     ("state".to_owned(), Value::String("open".to_owned())),
///     // What the server sends for `recordVersion(n) AS version`.
///     ("version".to_owned(), Value::Bytes(vec![0, 6, 60, 154, 0, 0, 0, 1])),
/// ]);
/// assert_eq!(record_version(&row, "version")?, Some(0x0006_3c9a_0000_0001));
/// # Ok::<(), coordinode_client::ClientError>(())
/// ```
///
/// # Errors
///
/// [`ClientError::InvalidArgument`] when the row has no such column, or the
/// column holds anything but a version: another type, a BINARY value of
/// another length, or the zero no write has. No version is guessed from it.
pub fn record_version(row: &Row, column: &str) -> Result<Option<u64>, ClientError> {
    let not_a_version = |found: &str| {
        ClientError::InvalidArgument(format!(
            "column {column:?} holds {found}, not a recordVersion() result"
        ))
    };
    let token = match row.get(column) {
        None => {
            return Err(ClientError::InvalidArgument(format!(
                "the row has no column {column:?}"
            )));
        }
        Some(Value::Null) => return Ok(None),
        Some(Value::Bytes(token)) => token,
        Some(_) => return Err(not_a_version("a value of another type")),
    };
    let token: [u8; 8] = token
        .as_slice()
        .try_into()
        .map_err(|_| not_a_version(&format!("{} bytes", token.len())))?;
    match u64::from_be_bytes(token) {
        0 => Err(not_a_version("a zero version")),
        version => Ok(Some(version)),
    }
}

/// Convert a proto `PropertyValue` to a client-side [`Value`].
///
/// # Errors
///
/// [`ClientError::UnexpectedAnswer`] for a document whose bytes are not
/// exactly one MessagePack value.
pub(crate) fn from_proto(pv: PropertyValue) -> Result<Value, ClientError> {
    Ok(match pv.value {
        None => Value::Null,
        Some(property_value::Value::IntValue(i)) => Value::Int(i),
        Some(property_value::Value::FloatValue(f)) => Value::Float(f),
        Some(property_value::Value::StringValue(s)) => Value::String(s),
        Some(property_value::Value::BoolValue(b)) => Value::Bool(b),
        Some(property_value::Value::BytesValue(b)) => Value::Bytes(b),
        Some(property_value::Value::DocumentValue(b)) => Value::Document(decode_document(&b)?),
        Some(property_value::Value::TimestampValue(ts)) => Value::Timestamp(ts.unix_micros),
        Some(property_value::Value::VectorValue(v)) => Value::Vector(v.values),
        Some(property_value::Value::ListValue(l)) => Value::List(
            l.values
                .into_iter()
                .map(from_proto)
                .collect::<Result<_, _>>()?,
        ),
        Some(property_value::Value::MapValue(m)) => Value::Map(
            m.entries
                .into_iter()
                .map(|(k, v)| Ok((k, from_proto(v)?)))
                .collect::<Result<_, ClientError>>()?,
        ),
        Some(property_value::Value::MultiVectorValue(mv)) => {
            Value::MultiVector(mv.rows.into_iter().map(|row| row.values).collect())
        }
        Some(property_value::Value::PathValue(p)) => Value::Path(Path {
            nodes: p.nodes,
            rels: p
                .rels
                .into_iter()
                .map(|r| {
                    Ok(PathRel {
                        edge_type: r.edge_type,
                        source: r.source,
                        target: r.target,
                        discriminator: r.discriminator.map(from_proto).transpose()?,
                    })
                })
                .collect::<Result<_, ClientError>>()?,
        }),
    })
}

/// The document `bytes` encode: exactly one MessagePack value.
fn decode_document(bytes: &[u8]) -> Result<rmpv::Value, ClientError> {
    let mut rest = bytes;
    let value = rmpv::decode::read_value(&mut rest).map_err(|e| {
        ClientError::UnexpectedAnswer(format!("a document is not a MessagePack value: {e}"))
    })?;
    if !rest.is_empty() {
        return Err(ClientError::UnexpectedAnswer(format!(
            "a document is one MessagePack value; {} bytes follow it",
            rest.len()
        )));
    }
    // `rmpv` reads 0xc1, which begins no value, as nil. The same byte is data
    // inside one, though never in UTF-8, so a document that holds it is read
    // once more by a reader that refuses the marker.
    if bytes.contains(&0xc1) {
        rmp_serde::from_slice::<serde::de::IgnoredAny>(bytes).map_err(|e| {
            ClientError::UnexpectedAnswer(format!("a document is not a MessagePack value: {e}"))
        })?;
    }
    Ok(value)
}

/// The MessagePack encoding of `document`.
#[expect(
    clippy::expect_used,
    reason = "the encoder fails only when its writer does, and a Vec<u8> never does"
)]
fn encode_document(document: &rmpv::Value) -> Vec<u8> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, document).expect("a Vec<u8> accepts every write");
    bytes
}

/// Convert a client-side [`Value`] to a proto `PropertyValue`.
///
/// Used when passing query parameters.
pub(crate) fn to_proto(value: Value) -> PropertyValue {
    use crate::proto::common::{PropertyList, PropertyMap, Timestamp, Vector};

    let v = match value {
        Value::Null => None,
        Value::Bool(b) => Some(property_value::Value::BoolValue(b)),
        Value::Int(i) => Some(property_value::Value::IntValue(i)),
        Value::Float(f) => Some(property_value::Value::FloatValue(f)),
        Value::String(s) => Some(property_value::Value::StringValue(s)),
        Value::Timestamp(unix_micros) => Some(property_value::Value::TimestampValue(Timestamp {
            unix_micros,
        })),
        Value::Bytes(b) => Some(property_value::Value::BytesValue(b)),
        Value::Document(d) => Some(property_value::Value::DocumentValue(encode_document(&d))),
        Value::Vector(v) => Some(property_value::Value::VectorValue(Vector { values: v })),
        Value::List(l) => Some(property_value::Value::ListValue(PropertyList {
            values: l.into_iter().map(to_proto).collect(),
        })),
        Value::Map(m) => Some(property_value::Value::MapValue(PropertyMap {
            entries: m.into_iter().map(|(k, v)| (k, to_proto(v))).collect(),
        })),
        Value::MultiVector(rows) => Some(property_value::Value::MultiVectorValue(
            crate::proto::common::MultiVector {
                rows: rows.into_iter().map(|values| Vector { values }).collect(),
            },
        )),
        Value::Path(p) => Some(property_value::Value::PathValue(
            crate::proto::common::Path {
                nodes: p.nodes,
                rels: p
                    .rels
                    .into_iter()
                    .map(|r| crate::proto::common::PathRel {
                        edge_type: r.edge_type,
                        source: r.source,
                        target: r.target,
                        discriminator: r.discriminator.map(to_proto),
                    })
                    .collect(),
            },
        )),
    };
    PropertyValue { value: v }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
