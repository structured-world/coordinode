//! Unordered members of a document: the lists a property declares compared
//! by what they hold, never by where a member stands.
//!
//! A declaration names a list by the fields leading to it below the
//! property; a list on the way is passed through, so the name reaches the
//! list inside every element. Everywhere, declared or not, the fields of a
//! map compare by name, a list that is not declared by position, and scalars
//! by type and value.

use core::cmp::Ordering;

use rmpv::Value;

use crate::budget::{Meter, Unmetered, put_in_order, sort_bytes, sort_metered};
use crate::graph::types::document_copied_bytes_metered;

/// What a document breaks of the unordered members declared for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemberError {
    /// The list at `path` holds a member twice.
    Repeated {
        /// The fields leading to the list, joined by `.`; empty for the
        /// value itself.
        path: String,
    },
    /// The value at `path` is declared a list of unordered members and is
    /// neither a list nor absent.
    NotAList {
        /// As for [`Self::Repeated`].
        path: String,
    },
}

/// The fields of a map, each its name and its value.
type Fields = [(Value, Value)];

/// The declared paths still leading somewhere below the value in hand, each
/// cut down to what remains of it.
pub(crate) type Remaining<'p, S> = Vec<&'p [S]>;

/// Whether the value in hand is itself declared: a path ends at it.
pub(crate) fn ends_here<S>(paths: &[&[S]]) -> bool {
    paths.iter().any(|p| p.is_empty())
}

/// The paths that go on below the value in hand. Takes no more memory than
/// `paths`.
pub(crate) fn below<'p, S>(paths: &[&'p [S]]) -> Remaining<'p, S> {
    listed(paths.iter().copied().filter(|p| !p.is_empty()))
}

/// The paths that go on through field `key`, without it. Takes no more memory
/// than `paths`.
pub(crate) fn through<'p, S: AsRef<str>>(paths: &[&'p [S]], key: &Value) -> Remaining<'p, S> {
    let Some(key) = key.as_str() else {
        return Vec::new();
    };
    listed(paths.iter().filter_map(|p| match p.split_first() {
        Some((first, rest)) if first.as_ref() == key => Some(rest),
        _ => None,
    }))
}

/// A list with room for `paths` alone: one grown as they come takes more, and
/// one with room for all there may be is made for none.
fn listed<'p, S: 'p>(paths: impl Iterator<Item = &'p [S]> + Clone) -> Remaining<'p, S> {
    let mut list = Vec::with_capacity(paths.clone().count());
    list.extend(paths);
    list
}

/// The kinds of value, in the order values of different kinds sort in. Every
/// number is one kind, whatever holds it: a number is the value it
/// represents.
fn rank(value: &Value) -> u8 {
    match value {
        Value::Nil => 0,
        Value::Boolean(_) => 1,
        Value::Integer(_) | Value::F32(_) | Value::F64(_) => 2,
        Value::String(_) => 5,
        Value::Binary(_) => 6,
        Value::Array(_) => 7,
        Value::Map(_) => 8,
        Value::Ext(..) => 9,
    }
}

/// A number as it is compared: an integer whole, a float as the binary
/// value it holds.
#[derive(Clone, Copy)]
enum Number {
    Integer(i128),
    Float(f64),
}

fn number(value: &Value) -> Option<Number> {
    match value {
        Value::Integer(i) => i
            .as_i64()
            .map(i128::from)
            .or_else(|| i.as_u64().map(i128::from))
            .map(Number::Integer),
        Value::F32(f) => Some(Number::Float(f64::from(*f))),
        Value::F64(f) => Some(Number::Float(*f)),
        _ => None,
    }
}

/// An integer against a float, by the values they represent and without
/// rounding either: the float's whole part is compared as an integer, and
/// its fraction decides between equal whole parts. An infinity lies beyond
/// every integer, and a NaN after everything.
fn integer_to_float(integer: i128, float: f64) -> Ordering {
    // Every integer a document holds lies within these, which a float
    // represents exactly.
    const BELOW: f64 = -9_223_372_036_854_775_808.0;
    const ABOVE: f64 = 18_446_744_073_709_551_616.0;
    if float.is_nan() || float >= ABOVE {
        return Ordering::Less;
    }
    if float < BELOW {
        return Ordering::Greater;
    }
    let whole = float.trunc();
    // Exact: `whole` is an integer within the range above.
    integer.cmp(&(whole as i128)).then_with(|| {
        let fraction = float - whole;
        0.0_f64.partial_cmp(&fraction).unwrap_or(Ordering::Equal)
    })
}

/// Numbers by the values they represent: `1` and `1.0` are one number, as
/// are the two zeros; a NaN is the value it is and sorts after the rest.
fn number_order(a: Number, b: Number) -> Ordering {
    match (a, b) {
        (Number::Integer(a), Number::Integer(b)) => a.cmp(&b),
        (Number::Integer(a), Number::Float(b)) => integer_to_float(a, b),
        (Number::Float(a), Number::Integer(b)) => integer_to_float(b, a).reverse(),
        (Number::Float(a), Number::Float(b)) => match a.partial_cmp(&b) {
            Some(order) => order,
            None => a.is_nan().cmp(&b.is_nan()).then_with(|| a.total_cmp(&b)),
        },
    }
}

/// A total order of values, by kind and then by content: lists element by
/// element, maps pair by pair as they stand. Two values are the same value
/// exactly when it calls them equal, once their maps and declared lists
/// stand in this order ([`canonical`]). Each pair of values compared is a unit
/// of work of `meter`.
fn order<M: Meter>(a: &Value, b: &Value, meter: &mut M) -> Result<Ordering, M::Stop> {
    meter.work(1)?;
    if let (Some(a), Some(b)) = (number(a), number(b)) {
        return Ok(number_order(a, b));
    }
    Ok(match (a, b) {
        (Value::Boolean(a), Value::Boolean(b)) => a.cmp(b),
        (Value::String(a), Value::String(b)) => a.as_bytes().cmp(b.as_bytes()),
        (Value::Binary(a), Value::Binary(b)) => a.cmp(b),
        (Value::Array(a), Value::Array(b)) => {
            for (a, b) in a.iter().zip(b) {
                let order = order(a, b, meter)?;
                if order.is_ne() {
                    return Ok(order);
                }
            }
            a.len().cmp(&b.len())
        }
        (Value::Map(a), Value::Map(b)) => {
            for ((a_key, a), (b_key, b)) in a.iter().zip(b) {
                let mut found = order(a_key, b_key, meter)?;
                if found.is_eq() {
                    found = order(a, b, meter)?;
                }
                if found.is_ne() {
                    return Ok(found);
                }
            }
            a.len().cmp(&b.len())
        }
        (Value::Ext(at, a), Value::Ext(bt, b)) => at.cmp(bt).then_with(|| a.cmp(b)),
        _ => rank(a).cmp(&rank(b)),
    })
}

/// A copy of `value` as it stands, `meter` paying for all of it outside the
/// value itself, each value in it a unit of its work before any is copied.
fn copied<M: Meter>(value: &Value, meter: &mut M) -> Result<Value, M::Stop> {
    let bytes = document_copied_bytes_metered(value, meter)?;
    // The slot of the value is of the list it goes into.
    meter.scratch(bytes - size_of::<Value>() as u64)?;
    Ok(value.clone())
}

/// `value` with every map's fields and every declared list's members in
/// [`order`]: the one form all values that are the same value share. `meter`
/// goes on paying for the copy, except the slot of the value itself.
fn canonical<S: AsRef<str>, M: Meter>(
    value: &Value,
    paths: &[&[S]],
    meter: &mut M,
) -> Result<Value, M::Stop> {
    match value {
        Value::Map(fields) => {
            meter.work(1)?;
            let before = meter.held();
            // One list of the paths going on at a time, no longer than this.
            meter.scratch(size_of_val(paths) as u64)?;
            let fields = by_name(fields, meter)?;
            let aside = meter.held() - before;
            meter.scratch(size_of::<(Value, Value)>() as u64 * fields.len() as u64)?;
            let mut copy = Vec::with_capacity(fields.len());
            for (key, value) in fields {
                let value = canonical(value, &through(paths, key), meter)?;
                copy.push((copied(key, meter)?, value));
            }
            let kept = meter.held() - before - aside;
            meter.settle(before, kept)?;
            Ok(Value::Map(copy))
        }
        Value::Array(items) => {
            meter.work(1)?;
            let before = meter.held();
            meter.scratch(size_of_val(paths) as u64)?;
            let aside = meter.held() - before;
            let inner = below(paths);
            let copy = if ends_here(paths) {
                members_in_order(items, &inner, meter)?
            } else {
                canonical_items(items, &inner, meter)?
            };
            let kept = meter.held() - before - aside;
            meter.settle(before, kept)?;
            Ok(Value::Array(copy))
        }
        other => copied(other, meter),
    }
}

/// The [`canonical`] form of each of `items`, which `meter` goes on paying
/// for.
fn canonical_items<S: AsRef<str>, M: Meter>(
    items: &[Value],
    inner: &[&[S]],
    meter: &mut M,
) -> Result<Vec<Value>, M::Stop> {
    meter.scratch(size_of_val(items) as u64)?;
    let mut copy = Vec::with_capacity(items.len());
    for item in items {
        copy.push(canonical(item, inner, meter)?);
    }
    Ok(copy)
}

/// The members `items` of a declared list, each in its [`canonical`] form, in
/// [`order`]. `meter` goes on paying for them.
fn members_in_order<S: AsRef<str>, M: Meter>(
    items: &[Value],
    inner: &[&[S]],
    meter: &mut M,
) -> Result<Vec<Value>, M::Stop> {
    let mut members = canonical_items(items, inner, meter)?;
    let before = meter.held();
    let mut order = places_in_order(0..members.len(), |at| &members[at], meter)?;
    put_in_order(&mut members, &mut order, meter)?;
    drop(order);
    meter.settle(before, 0)?;
    Ok(members)
}

/// The numbers `places` in the [`order`] of the values `at` finds there. The
/// numbers stay paid for by `meter`, the room they were sorted in does not.
fn places_in_order<'v, M: Meter>(
    places: core::ops::Range<usize>,
    at: impl Fn(usize) -> &'v Value,
    meter: &mut M,
) -> Result<Vec<usize>, M::Stop> {
    let count = places.len();
    meter.scratch((count * size_of::<usize>()) as u64)?;
    let before = meter.held();
    meter.scratch(sort_bytes::<usize>(count))?;
    let mut places: Vec<usize> = places.collect();
    sort_metered(&mut places, meter, |&x, &y, meter| {
        order(at(x), at(y), meter)
    })?;
    meter.settle(before, 0)?;
    Ok(places)
}

/// Whether `a` and `b` are the same document under the unordered members
/// `sets` declares: the fields of a map by name, the members of a declared
/// list as a whole whatever their order, any other list by position.
///
/// Nothing is copied but the members of a declared list that stand in another
/// order. `meter` counts the values compared and pays for what the comparison
/// allocates before it does; none of that is held when it returns.
///
/// # Errors
///
/// What `meter` stopped the comparison with.
pub fn same_document<S: AsRef<str>, M: Meter>(
    a: &Value,
    b: &Value,
    sets: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    let before = meter.held();
    let same = match (a, b) {
        (Value::Map(left), Value::Map(right)) => {
            meter.work(1)?;
            left.len() == right.len() && same_fields(left, right, sets, meter)?
        }
        (Value::Array(left), Value::Array(right)) => {
            meter.work(1)?;
            left.len() == right.len() && same_items(left, right, sets, meter)?
        }
        _ => return Ok(order(a, b, meter)?.is_eq()),
    };
    meter.settle(before, 0)?;
    Ok(same)
}

/// Whether two lists of one length are the same list. What it allocates stays
/// paid for by `meter`.
fn same_items<S: AsRef<str>, M: Meter>(
    left: &[Value],
    right: &[Value],
    paths: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    meter.scratch(size_of_val(paths) as u64)?;
    let inner = below(paths);
    // Members in the same order are the common case and need no copy.
    let mut in_place = true;
    for (l, r) in left.iter().zip(right) {
        if !same_document(l, r, &inner, meter)? {
            in_place = false;
            break;
        }
    }
    if in_place || !ends_here(paths) {
        return Ok(in_place);
    }
    let left = members_in_order(left, &inner, meter)?;
    let right = members_in_order(right, &inner, meter)?;
    same_order(&left, &right, meter)
}

/// Whether two lists in their [`canonical`] form are the same one.
fn same_order<M: Meter>(left: &[Value], right: &[Value], meter: &mut M) -> Result<bool, M::Stop> {
    for (l, r) in left.iter().zip(right) {
        if order(l, r, meter)?.is_ne() {
            return Ok(false);
        }
    }
    Ok(left.len() == right.len())
}

/// How many fields of two maps, from the first on, stand under the same
/// names.
fn aligned<M: Meter>(
    left: &[(Value, Value)],
    right: &[(Value, Value)],
    meter: &mut M,
) -> Result<usize, M::Stop> {
    let mut count = 0;
    for ((l, _), (r, _)) in left.iter().zip(right) {
        if order(l, r, meter)?.is_ne() {
            break;
        }
        count += 1;
    }
    Ok(count)
}

/// Whether two maps of one length hold the same fields. Fields standing in
/// the same order are compared in place; from the first that does not, both
/// maps are read in the order of their names. What it allocates stays paid
/// for by `meter`.
fn same_fields<S: AsRef<str>, M: Meter>(
    left: &[(Value, Value)],
    right: &[(Value, Value)],
    paths: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    // One list of the paths going on at a time, no longer than this.
    meter.scratch(size_of_val(paths) as u64)?;
    let aligned = aligned(left, right, meter)?;
    let (in_place, left) = left.split_at(aligned);
    let (beside, right) = right.split_at(aligned);
    for ((key, l), (_, r)) in in_place.iter().zip(beside) {
        if !same_document(l, r, &through(paths, key), meter)? {
            return Ok(false);
        }
    }
    if left.is_empty() {
        return Ok(true);
    }
    let (left, right) = (by_name(left, meter)?, by_name(right, meter)?);
    for ((l_key, l), (r_key, r)) in left.into_iter().zip(right) {
        if order(l_key, r_key, meter)?.is_ne()
            || !same_document(l, r, &through(paths, l_key), meter)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `value` made ready to be compared many times under `sets`: every
/// declared list holds its members in the one order all equal lists share,
/// each member in its canonical form; everything else stands as it was. A
/// comparison against it ([`same_prepared`]) then orders only the other
/// side. `meter` pays for the copy, except the slot of the value itself, and
/// for what making it takes besides.
///
/// # Errors
///
/// What `meter` stopped with.
pub fn prepare<S: AsRef<str>, M: Meter>(
    value: &Value,
    sets: &[&[S]],
    meter: &mut M,
) -> Result<Value, M::Stop> {
    if sets.is_empty() {
        return copied(value, meter);
    }
    let before = meter.held();
    // One list of the paths going on at a time, no longer than this.
    meter.scratch(size_of_val(sets) as u64)?;
    let aside = meter.held() - before;
    let prepared = match value {
        Value::Map(fields) => {
            meter.scratch(size_of_val(&fields[..]) as u64)?;
            let mut copy = Vec::with_capacity(fields.len());
            for (key, value) in fields {
                let value = prepare(value, &through(sets, key), meter)?;
                copy.push((copied(key, meter)?, value));
            }
            Value::Map(copy)
        }
        Value::Array(items) => {
            let inner = below(sets);
            Value::Array(if ends_here(sets) {
                members_in_order(items, &inner, meter)?
            } else {
                meter.scratch(size_of_val(&items[..]) as u64)?;
                let mut copy = Vec::with_capacity(items.len());
                for item in items {
                    copy.push(prepare(item, &inner, meter)?);
                }
                copy
            })
        }
        other => copied(other, meter)?,
    };
    let kept = meter.held() - before - aside;
    meter.settle(before, kept)?;
    Ok(prepared)
}

/// [`same_document`] of `a` and `b`, with `prepared` being `b` as
/// [`prepare`] made it under the same `sets`: where a declared list of `a`
/// stands in another order than `b`'s, only `a`'s members are ordered.
///
/// # Errors
///
/// What `meter` stopped the comparison with.
pub fn same_prepared<S: AsRef<str>, M: Meter>(
    a: &Value,
    b: &Value,
    prepared: &Value,
    sets: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    if sets.is_empty() {
        return same_document(a, b, sets, meter);
    }
    let before = meter.held();
    let same = match (a, b, prepared) {
        (Value::Map(left), Value::Map(right), Value::Map(ready)) => {
            meter.work(1)?;
            left.len() == right.len()
                && right.len() == ready.len()
                && same_prepared_fields(left, (right, ready), sets, meter)?
        }
        (Value::Array(left), Value::Array(right), Value::Array(ready)) => {
            meter.work(1)?;
            left.len() == right.len()
                && right.len() == ready.len()
                && same_prepared_items(left, (right, ready), sets, meter)?
        }
        _ => return same_document(a, b, sets, meter),
    };
    meter.settle(before, 0)?;
    Ok(same)
}

/// [`same_fields`] against a map prepared as `ready`. What it allocates stays
/// paid for by `meter`.
fn same_prepared_fields<S: AsRef<str>, M: Meter>(
    left: &[(Value, Value)],
    (right, ready): (&Fields, &Fields),
    sets: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    meter.scratch(size_of_val(sets) as u64)?;
    let aligned = aligned(left, right, meter)?;
    // `prepare` keeps the fields of a map where they stood.
    for (at, (key, value)) in left[..aligned].iter().enumerate() {
        let sets = through(sets, key);
        if !same_prepared(value, &right[at].1, &ready[at].1, &sets, meter)? {
            return Ok(false);
        }
    }
    if aligned == left.len() {
        return Ok(true);
    }
    let ours = by_name(&left[aligned..], meter)?;
    let theirs = places_in_order(aligned..right.len(), |at| &right[at].0, meter)?;
    for ((key, value), at) in ours.into_iter().zip(theirs) {
        if order(key, &right[at].0, meter)?.is_ne()
            || !same_prepared(
                value,
                &right[at].1,
                &ready[at].1,
                &through(sets, key),
                meter,
            )?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// [`same_items`] against a list prepared as `ready`. What it allocates stays
/// paid for by `meter`.
fn same_prepared_items<S: AsRef<str>, M: Meter>(
    left: &[Value],
    (right, ready): (&[Value], &[Value]),
    sets: &[&[S]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    meter.scratch(size_of_val(sets) as u64)?;
    let inner = below(sets);
    let declared = ends_here(sets);
    let mut in_place = true;
    for ((l, r), ready) in left.iter().zip(right).zip(ready) {
        // The members of a declared list stand elsewhere in `ready`.
        let same = if declared {
            same_document(l, r, &inner, meter)?
        } else {
            same_prepared(l, r, ready, &inner, meter)?
        };
        if !same {
            in_place = false;
            break;
        }
    }
    if in_place || !declared {
        return Ok(in_place);
    }
    same_order(&members_in_order(left, &inner, meter)?, ready, meter)
}

/// The fields of a map, in the order of their names. The list of them stays
/// paid for by `meter`, the room it was sorted in does not.
fn by_name<'v, M: Meter>(
    fields: &'v [(Value, Value)],
    meter: &mut M,
) -> Result<Vec<&'v (Value, Value)>, M::Stop> {
    meter.scratch((fields.len() * size_of::<&(Value, Value)>()) as u64)?;
    let before = meter.held();
    meter.scratch(sort_bytes::<&(Value, Value)>(fields.len()))?;
    let mut fields: Vec<&(Value, Value)> = fields.iter().collect();
    sort_metered(&mut fields, meter, |(a, _), (b, _), meter| {
        order(a, b, meter)
    })?;
    meter.settle(before, 0)?;
    Ok(fields)
}

/// Check `value` against the unordered members `sets` declares: every
/// declared list holds each member once, and what stands at a declared path
/// is a list or absent.
///
/// # Errors
///
/// The first list found holding a member twice, or the first declared path
/// holding something else than a list, with the path to it.
pub fn check_members<S: AsRef<str>>(value: &Value, sets: &[&[S]]) -> Result<(), MemberError> {
    let mut at = Vec::new();
    check(value, sets, &mut at)
}

fn check<'v, S: AsRef<str>>(
    value: &'v Value,
    paths: &[&[S]],
    at: &mut Vec<&'v str>,
) -> Result<(), MemberError> {
    let inner = below(paths);
    if ends_here(paths) {
        match value {
            Value::Array(items) => {
                let Ok(members) = members_in_order(items, &inner, &mut Unmetered);
                for pair in members.windows(2) {
                    let Ok(order) = order(&pair[0], &pair[1], &mut Unmetered);
                    if order.is_eq() {
                        return Err(MemberError::Repeated { path: at.join(".") });
                    }
                }
            }
            Value::Nil => {}
            _ => return Err(MemberError::NotAList { path: at.join(".") }),
        }
    }
    if inner.is_empty() {
        return Ok(());
    }
    match value {
        Value::Map(fields) => {
            for (key, value) in fields {
                let next = through(&inner, key);
                if let (false, Some(key)) = (next.is_empty(), key.as_str()) {
                    at.push(key);
                    check(value, &next, at)?;
                    at.pop();
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                check(item, &inner, at)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests;
