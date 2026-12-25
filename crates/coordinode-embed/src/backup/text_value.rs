//! How the text dumps write a value: as JSON, of which the value can be read
//! back whole.
//!
//! JSON has fewer types than a property, so a value it has none for is an
//! object with one field that names the type: `{"_binary": "00ff"}`. An
//! object of one field whose name begins with `_` is therefore always such a
//! value, and a map that looks like one is written as `{"_map": {...}}`. Any
//! other object is the map it spells.

use coordinode_core::graph::types::{GeoValue, PathRel, PathValue, Value};
use serde_json::{Map as JsonMap, Number, Value as Json, json};

use super::export::hex;
use super::restore::RestoreError;

/// `value` as a text dump writes it.
pub(super) fn encode(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Int(i) => Json::from(*i),
        Value::Float(f) => encode_float(*f),
        Value::String(s) => Json::String(s.clone()),
        Value::Timestamp(ts) => typed("_timestamp", Json::from(*ts)),
        Value::Vector(v) => typed("_vector", encode_vector(v)),
        Value::Blob(b) => typed("_blob_ref", Json::String(hex::encode(b))),
        Value::Array(items) => Json::Array(items.iter().map(encode).collect()),
        Value::Map(fields) => {
            let object: JsonMap<String, Json> = fields
                .iter()
                .map(|(name, value)| (name.clone(), encode(value)))
                .collect();
            if type_of(&object).is_some() {
                typed("_map", Json::Object(object))
            } else {
                Json::Object(object)
            }
        }
        Value::Geo(GeoValue::Point { lat, lon }) => json!({ "_geo": { "Point": {
            "lat": encode_float(*lat),
            "lon": encode_float(*lon),
        }}}),
        Value::Binary(b) => typed("_binary", Json::String(hex::encode(b))),
        Value::Document(document) => typed("_document", encode_document(document)),
        Value::MultiVector(rows) => typed(
            "_multi_vector",
            Json::Array(rows.iter().map(|row| encode_vector(row)).collect()),
        ),
        Value::Path(path) => json!({ "_path": {
            "nodes": path.nodes,
            "rels": path.rels.iter().map(encode_path_rel).collect::<Vec<_>>(),
        }}),
    }
}

/// `body` as a value of the type `name`. Takes it whole: `json!` would copy
/// it, and once more for every value it is nested in.
fn typed(name: &str, body: Json) -> Json {
    Json::Object(JsonMap::from_iter([(name.to_owned(), body)]))
}

/// The value `json` of a dump stands for.
///
/// # Errors
///
/// `json` names a type and is no value of it, or a type no dump writes.
pub(super) fn decode(json: &Json) -> Result<Value, RestoreError> {
    let object = match json {
        Json::Array(items) => {
            return Ok(Value::Array(
                items.iter().map(decode).collect::<Result<_, _>>()?,
            ));
        }
        Json::Object(object) => object,
        scalar => return Ok(plain(scalar)),
    };
    let Some((name, body)) = type_of(object) else {
        return Ok(Value::Map(decode_fields(object)?));
    };
    let decoded = match name {
        "_timestamp" => body.as_i64().map(Value::Timestamp),
        "_float" => decode_float(json).map(Value::Float),
        "_vector" => decode_vector(body).map(Value::Vector),
        "_multi_vector" => body
            .as_array()
            .and_then(|rows| rows.iter().map(decode_vector).collect())
            .and_then(Value::try_multi_vector),
        "_blob_ref" => decode_bytes(body).map(Value::Blob),
        "_binary" => decode_bytes(body).map(Value::Binary),
        "_geo" => decode_point(body).map(Value::Geo),
        "_map" => match body.as_object() {
            Some(fields) => Some(Value::Map(decode_fields(fields)?)),
            None => None,
        },
        "_document" => Some(Value::Document(decode_document(body)?)),
        "_path" => decode_path(body)?.map(Value::Path),
        _ => None,
    };
    decoded.ok_or_else(|| no_value(name, body))
}

/// The value `json` of another product's export stands for: a map is one,
/// whatever its fields are called.
pub(super) fn decode_import(json: &Json) -> Value {
    match json {
        Json::Array(items) => Value::Array(items.iter().map(decode_import).collect()),
        Json::Object(object) => Value::Map(
            object
                .iter()
                .map(|(name, value)| (name.clone(), decode_import(value)))
                .collect(),
        ),
        scalar => plain(scalar),
    }
}

/// The value of a JSON scalar; an array or an object is none.
fn plain(json: &Json) -> Value {
    match json {
        Json::Bool(b) => Value::Bool(*b),
        Json::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => Value::Int(i),
            (None, Some(f)) => Value::Float(f),
            (None, None) => Value::Null,
        },
        Json::String(s) => Value::String(s.clone()),
        Json::Null | Json::Array(_) | Json::Object(_) => Value::Null,
    }
}

/// The type `object` names and what it holds of it, when it is a value JSON
/// has no type for.
fn type_of(object: &JsonMap<String, Json>) -> Option<(&str, &Json)> {
    let mut fields = object.iter();
    match (fields.next(), fields.next()) {
        (Some((name, body)), None) if names_type(name) => Some((name, body)),
        _ => None,
    }
}

/// Whether an object whose one field is `name` is a value of a type.
fn names_type(name: &str) -> bool {
    name.starts_with('_')
}

fn no_value(name: &str, body: &Json) -> RestoreError {
    RestoreError::InvalidFormat(format!(
        "{{\"{name}\": {body}}} is no value of a dump; a map of this one field is written \
         {{\"_map\": {{\"{name}\": ...}}}}"
    ))
}

fn decode_fields(
    fields: &JsonMap<String, Json>,
) -> Result<std::collections::BTreeMap<String, Value>, RestoreError> {
    fields
        .iter()
        .map(|(name, value)| Ok((name.clone(), decode(value)?)))
        .collect()
}

/// JSON has no number that is not finite.
fn encode_float(f: f64) -> Json {
    match Number::from_f64(f) {
        Some(number) => Json::Number(number),
        None if f.is_nan() => json!({ "_float": "NaN" }),
        None if f > 0.0 => json!({ "_float": "Infinity" }),
        None => json!({ "_float": "-Infinity" }),
    }
}

fn decode_float(json: &Json) -> Option<f64> {
    let Json::Object(object) = json else {
        return json.as_f64();
    };
    match type_of(object)? {
        ("_float", Json::String(name)) => match name.as_str() {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

fn encode_vector(vector: &[f32]) -> Json {
    Json::Array(vector.iter().map(|x| encode_float(f64::from(*x))).collect())
}

/// Every `f32` is written as the `f64` equal to it, so narrowing gives it
/// back.
fn decode_vector(json: &Json) -> Option<Vec<f32>> {
    json.as_array()?
        .iter()
        .map(|x| decode_float(x).map(|x| x as f32))
        .collect()
}

fn decode_bytes(json: &Json) -> Option<Vec<u8>> {
    hex::decode(json.as_str()?)
}

fn decode_point(json: &Json) -> Option<GeoValue> {
    let point = json.get("Point")?;
    Some(GeoValue::Point {
        lat: decode_float(point.get("lat")?)?,
        lon: decode_float(point.get("lon")?)?,
    })
}

fn encode_path_rel(rel: &PathRel) -> Json {
    let mut json = json!({
        "type": rel.edge_type,
        "source": rel.source,
        "target": rel.target,
    });
    if let Some(discriminator) = &rel.discriminator {
        json["discriminator"] = encode(discriminator);
    }
    json
}

fn decode_path(json: &Json) -> Result<Option<PathValue>, RestoreError> {
    let lists = (
        json.get("nodes").and_then(Json::as_array),
        json.get("rels").and_then(Json::as_array),
    );
    let (Some(nodes), Some(steps)) = lists else {
        return Ok(None);
    };
    let Some(nodes) = nodes.iter().map(Json::as_u64).collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let mut rels = Vec::with_capacity(steps.len());
    for step in steps {
        let (Some(edge_type), Some(source), Some(target)) = (
            step.get("type").and_then(Json::as_str),
            step.get("source").and_then(Json::as_u64),
            step.get("target").and_then(Json::as_u64),
        ) else {
            return Ok(None);
        };
        rels.push(PathRel {
            edge_type: edge_type.to_owned(),
            source,
            target,
            discriminator: step.get("discriminator").map(decode).transpose()?,
        });
    }
    Ok(Some(PathValue { nodes, rels }))
}

/// A nested document as a text dump writes it: by the rules of [`encode`],
/// for the types MessagePack has.
fn encode_document(document: &rmpv::Value) -> Json {
    use rmpv::Value as Doc;
    match document {
        Doc::Nil => Json::Null,
        Doc::Boolean(b) => Json::Bool(*b),
        Doc::Integer(i) => match i.as_u64() {
            Some(unsigned) => Json::from(unsigned),
            // An integer that is not unsigned is signed.
            None => i.as_i64().map_or(Json::Null, Json::from),
        },
        Doc::F32(f) => typed("_f32", encode_float(f64::from(*f))),
        Doc::F64(f) => encode_float(*f),
        Doc::String(s) => match s.as_str() {
            Some(text) => Json::String(text.to_owned()),
            // MessagePack does not hold a string to UTF-8.
            None => typed("_string", Json::String(hex::encode(s.as_bytes()))),
        },
        Doc::Binary(b) => typed("_binary", Json::String(hex::encode(b))),
        Doc::Ext(kind, data) => json!({ "_ext": { "type": kind, "data": hex::encode(data) } }),
        Doc::Array(items) => Json::Array(items.iter().map(encode_document).collect()),
        Doc::Map(entries) => encode_entries(entries),
    }
}

/// A map of a document: an object where an object can say it, whose fields
/// are named by text, each once and in order, and otherwise the list of its
/// entries, `{"_entries": [[key, value], ...]}`.
fn encode_entries(entries: &[(rmpv::Value, rmpv::Value)]) -> Json {
    // Told by the keys alone, before any value is encoded.
    let names_no_type = !matches!(entries, [(key, _)] if key.as_str().is_some_and(names_type));
    let object = names_no_type
        && entries.iter().all(|(key, _)| key.as_str().is_some())
        && entries.is_sorted_by(|(a, _), (b, _)| a.as_str() < b.as_str());
    if object {
        let fields = entries
            .iter()
            .filter_map(|(key, value)| Some((key.as_str()?.to_owned(), encode_document(value))));
        return Json::Object(fields.collect());
    }
    let entries = entries
        .iter()
        .map(|(key, value)| Json::Array(vec![encode_document(key), encode_document(value)]));
    typed("_entries", Json::Array(entries.collect()))
}

fn decode_document(json: &Json) -> Result<rmpv::Value, RestoreError> {
    use rmpv::Value as Doc;
    let object = match json {
        Json::Null => return Ok(Doc::Nil),
        Json::Bool(b) => return Ok(Doc::Boolean(*b)),
        Json::Number(n) => {
            return Ok(match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(signed), ..) => Doc::from(signed),
                (None, Some(unsigned), _) => Doc::from(unsigned),
                (None, None, float) => float.map_or(Doc::Nil, Doc::F64),
            });
        }
        Json::String(s) => return Ok(Doc::from(s.as_str())),
        Json::Array(items) => {
            return Ok(Doc::Array(
                items
                    .iter()
                    .map(decode_document)
                    .collect::<Result<_, _>>()?,
            ));
        }
        Json::Object(object) => object,
    };
    let Some((name, body)) = type_of(object) else {
        let entries = object
            .iter()
            .map(|(name, value)| Ok((Doc::from(name.as_str()), decode_document(value)?)))
            .collect::<Result<_, RestoreError>>()?;
        return Ok(Doc::Map(entries));
    };
    let decoded = match name {
        "_float" => decode_float(json).map(Doc::F64),
        "_f32" => decode_float(body).map(|f| Doc::F32(f as f32)),
        "_string" => decode_bytes(body).and_then(string_of),
        "_binary" => decode_bytes(body).map(Doc::Binary),
        "_ext" => decode_ext(body),
        "_entries" => decode_entries(body)?,
        _ => None,
    };
    decoded.ok_or_else(|| no_value(name, body))
}

/// The string of a document made of `bytes`, which need not be UTF-8.
fn string_of(bytes: Vec<u8>) -> Option<rmpv::Value> {
    // Only its decoder makes a string of bytes that are not UTF-8.
    let length = u32::try_from(bytes.len()).ok()?;
    let mut encoded = Vec::with_capacity(bytes.len() + 5);
    encoded.push(0xdb); // str 32
    encoded.extend_from_slice(&length.to_be_bytes());
    encoded.extend_from_slice(&bytes);
    rmpv::decode::read_value(&mut encoded.as_slice()).ok()
}

fn decode_ext(json: &Json) -> Option<rmpv::Value> {
    let kind = i8::try_from(json.get("type")?.as_i64()?).ok()?;
    Some(rmpv::Value::Ext(kind, decode_bytes(json.get("data")?)?))
}

fn decode_entries(json: &Json) -> Result<Option<rmpv::Value>, RestoreError> {
    let Some(list) = json.as_array() else {
        return Ok(None);
    };
    let mut entries = Vec::with_capacity(list.len());
    for entry in list {
        let Some([key, value]) = entry.as_array().map(Vec::as_slice) else {
            return Ok(None);
        };
        entries.push((decode_document(key)?, decode_document(value)?));
    }
    Ok(Some(rmpv::Value::Map(entries)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests;
