//! Paths of a sought pattern that changes committed since lie in.

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    AdjDirection, decode_adj_key, decode_edge_props, decode_edgeprop_key, encode_adj_key_forward,
    encode_adj_key_reverse, encode_discriminated_edgeprop_key, encode_edgeprop_key,
    encode_temporal_edgeprop_key, split_discriminated_edgeprop_key,
};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::EDGE_TYPE_SCHEMA_KEY_PREFIX;
use coordinode_core::txn::sought::{Crossing, SoughtHop, SoughtPath, SoughtRelationship};
use rustc_hash::FxHashMap;

use super::super::decode_posting;
use super::{Search, UnseenMatch, later};
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

/// An end of a path.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Side {
    Start,
    End,
}

/// A place on the way along a path: at `node`, with `left` relationships of
/// hop `hop` still to cross towards `side`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Crossed {
    side: Side,
    hop: usize,
    left: u32,
    node: NodeId,
}

/// What is left of a path to go along.
#[derive(Clone, Copy)]
enum Way {
    /// The rest of a hop, and what follows it.
    Hop(Crossed),
    /// What follows `node`, which matches at `place`, towards `side`.
    From {
        side: Side,
        place: usize,
        node: NodeId,
    },
}

/// The one route being followed along a path.
struct Route {
    /// The node at each place named so far, under the first place of its
    /// name.
    nodes: Vec<Option<NodeId>>,
    /// The relationships crossed: the hop, the number of the type, the
    /// source and the target.
    crossed: Vec<(usize, usize, NodeId, NodeId)>,
}

/// The types a relationship can be of.
enum Types<'w> {
    Named(&'w [String]),
    Every(std::rc::Rc<[String]>),
}

impl core::ops::Deref for Types<'_> {
    type Target = [String];

    fn deref(&self) -> &[String] {
        match self {
            Self::Named(names) => names,
            Self::Every(names) => names,
        }
    }
}

/// The sought paths, with what is known of the way from each place to an
/// end. A place is walked once, so a path is decided in as many steps as the
/// relationships within its reach, whatever number of routes they make.
///
/// That a way leads to an end from each side decides a path whose nodes are
/// all named apart and whose hops cross one relationship each. In any other
/// ([`needs_route`]) the two ways can cross one relationship twice, or meet
/// a name at two nodes: there it only rules out, and one route is followed
/// to see that the path is there.
pub(super) struct Paths<'s> {
    paths: Vec<(&'s SoughtPath, FxHashMap<Crossed, bool>)>,
    /// Pays for what is remembered.
    held: Option<MemoryCharge<'s>>,
}

/// A relationship that changed: its type, source and target.
type Relationship<'a> = (&'a str, NodeId, NodeId);

impl<'s> Paths<'s> {
    pub(super) fn new(
        paths: impl Iterator<Item = &'s SoughtPath>,
        budget: Option<&'s QueryBudget>,
    ) -> Self {
        Self {
            paths: paths.map(|path| (path, FxHashMap::default())).collect(),
            held: budget.map(QueryBudget::empty_charge),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// Every path with the number it goes by.
    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, &'s SoughtPath)> + '_ {
        self.paths.iter().map(|(path, _)| *path).enumerate()
    }

    /// Record in `search` the relationships committed since the view that
    /// complete one of the paths.
    pub(super) fn by_written_relationships(
        &mut self,
        search: &mut Search<'_>,
    ) -> StorageResult<()> {
        let since = search.unseen_from;
        let adjacency = search
            .engine
            .may_have_changed_since(Partition::Adj, since)?;
        let properties = self.iter().any(|(_, path)| asks_for_properties(path))
            && search
                .engine
                .may_have_changed_since(Partition::EdgeProp, since)?;
        if !(adjacency || properties) {
            return Ok(());
        }
        // The relationship between two nodes in hand is looked up; the others
        // are found among all that were written since.
        let mut anywhere = Vec::new();
        for at in 0..self.paths.len() {
            let path = self.paths[at].0;
            match ends_in_hand(path) {
                Some(ends) => self.between(at, ends, search)?,
                None => anywhere.push(at),
            }
        }
        if anywhere.is_empty() {
            return Ok(());
        }
        if adjacency {
            self.by_added_members(&anywhere, search)?;
        }
        anywhere.retain(|&at| asks_for_properties(self.paths[at].0));
        if properties && !anywhere.is_empty() {
            self.by_written_properties(&anywhere, search)?;
        }
        Ok(())
    }

    /// Whether path `at` leads both ways from `node`, one matching its
    /// pattern at `place`.
    pub(super) fn leads_through(
        &mut self,
        at: usize,
        place: usize,
        node: NodeId,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        if !(self.leads(at, Side::Start, place, node, search)?
            && self.leads(at, Side::End, place, node, search)?)
        {
            return Ok(false);
        }
        let path = self.paths[at].0;
        if !needs_route(path) {
            return Ok(true);
        }
        let _route = search.reserve_route(path)?;
        let from = |side| Way::From { side, place, node };
        let mut route = Route::along(path);
        self.follows(
            at,
            &mut route,
            from(Side::Start),
            Some(from(Side::End)),
            search,
        )
    }

    /// Whether `route` can go on by `way` and then by `rest`, as a match
    /// goes: over no relationship twice within one hop, and with one node
    /// for each name.
    fn follows(
        &mut self,
        at: usize,
        route: &mut Route,
        way: Way,
        rest: Option<Way>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let from = match way {
            Way::Hop(from) => from,
            Way::From { side, place, node } => {
                let Some(pattern) = path.node_at(place) else {
                    return Ok(false);
                };
                let named = pattern.earlier_place().unwrap_or(place);
                let known = route.nodes[named];
                if known.is_some_and(|known| known != node) {
                    return Ok(false);
                }
                route.nodes[named] = Some(node);
                let follows = match hop_after(path, side, place) {
                    None => match rest {
                        Some(rest) => self.follows(at, route, rest, None, search)?,
                        None => true,
                    },
                    Some((hop, next)) => {
                        let mut follows = false;
                        for left in next.length.clone() {
                            let way = Way::Hop(Crossed {
                                side,
                                hop,
                                left,
                                node,
                            });
                            follows = self.follows(at, route, way, rest, search)?;
                            if follows {
                                break;
                            }
                        }
                        follows
                    }
                };
                if !follows {
                    route.nodes[named] = known;
                }
                return Ok(follows);
            }
        };
        if !self.crosses(at, from, search)? {
            return Ok(false);
        }
        let Crossed {
            side, hop, node, ..
        } = from;
        let Some(left) = from.left.checked_sub(1) else {
            let place = place_after(side, hop);
            return self.follows(at, route, Way::From { side, place, node }, rest, search);
        };
        let wanted = &path.hops[hop].relationship;
        let types = search.types_of(wanted)?;
        for (number, edge_type) in types.iter().enumerate() {
            for &outgoing in directions(wanted.crossing, side) {
                let key = if outgoing {
                    encode_adj_key_forward(edge_type, node)
                } else {
                    encode_adj_key_reverse(edge_type, node)
                };
                let Some(posting) = search.engine.get(Partition::Adj, &key)? else {
                    continue;
                };
                let _members = search.reserve_members(posting.len())?;
                for &next in decode_posting(&posting)?.as_slice() {
                    search.work(1)?;
                    let next = NodeId::from_raw(next);
                    let (source, target) = if outgoing { (node, next) } else { (next, node) };
                    let to = Crossed {
                        left,
                        node: next,
                        ..from
                    };
                    let relationship = (edge_type.as_str(), source, target);
                    if !(self.crosses(at, to, search)?
                        && search.holds_properties(wanted, relationship)?)
                    {
                        continue;
                    }
                    let step = (hop, number, source, target);
                    let before = route.crossed.iter().filter(|&&other| other == step).count();
                    if before > 0 && !search.has_more_than(before, wanted, relationship)? {
                        continue;
                    }
                    route.crossed.push(step);
                    if self.follows(at, route, Way::Hop(to), rest, search)? {
                        return Ok(true);
                    }
                    route.crossed.pop();
                }
            }
        }
        Ok(false)
    }

    /// Path `at` is one relationship between the nodes `ends`: whether it
    /// was written since, and matches now.
    fn between(
        &mut self,
        at: usize,
        (from, to): (NodeId, NodeId),
        search: &mut Search<'_>,
    ) -> StorageResult<()> {
        let path = self.paths[at].0;
        let since = search.unseen_from;
        for hop in &path.hops {
            let types = search.types_of(&hop.relationship)?;
            for edge_type in types.iter() {
                for (source, target) in orientations(hop.relationship.crossing, from, to) {
                    let relationship = (edge_type.as_str(), source, target);
                    search.work(1)?;
                    let key = encode_adj_key_forward(edge_type, source);
                    let mut commit_ts = None;
                    if search
                        .engine
                        .written_since_snapshot(Partition::Adj, &key, since)?
                    {
                        let mut paid = search.budget.map(QueryBudget::empty_charge);
                        let range = (
                            core::ops::Bound::Included(key.clone()),
                            core::ops::Bound::Included(key),
                        );
                        let added =
                            search
                                .engine
                                .adjacency_added_since(range, since, paid.as_mut())?;
                        commit_ts = added
                            .iter()
                            .filter(|added| added.members.contains(&target.as_raw()))
                            .map(|added| added.commit_ts)
                            .max();
                    }
                    if !hop.relationship.properties.is_empty() {
                        let prefix = encode_edgeprop_key(edge_type, source, target);
                        // The record of the pair, and those of its instances
                        // beneath its key.
                        for guard in search.engine.prefix_scan(Partition::EdgeProp, &prefix)? {
                            let key = guard.key()?;
                            search.work(1)?;
                            if search.engine.written_since_snapshot(
                                Partition::EdgeProp,
                                &key,
                                since,
                            )? && let Some((_, written)) =
                                search.engine.get_versioned(Partition::EdgeProp, &key)?
                            {
                                commit_ts = commit_ts.max(Some(written));
                            }
                        }
                    }
                    if let Some(commit_ts) = commit_ts
                        && search.is_there(&hop.relationship, relationship)?
                    {
                        search.found(UnseenMatch {
                            node: source,
                            commit_ts,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Judge the relationships added since by whether one of the paths
    /// `among` goes through them.
    fn by_added_members(&mut self, among: &[usize], search: &mut Search<'_>) -> StorageResult<()> {
        // Without a type every one can be of a path; else those of the types
        // named, each read once.
        let mut types: Vec<&str> = Vec::new();
        let mut any = false;
        for hop in among.iter().flat_map(|&at| &self.paths[at].0.hops) {
            any |= hop.relationship.types.is_empty();
            types.extend(hop.relationship.types.iter().map(String::as_str));
        }
        types.sort_unstable();
        types.dedup();
        let prefixes = if any {
            vec!["adj:".to_owned()]
        } else {
            types.iter().map(|t| format!("adj:{t}:out:")).collect()
        };
        for prefix in prefixes {
            // The first key past the prefix: ';' follows ':'.
            let mut past = prefix.clone().into_bytes();
            past.pop();
            past.push(b';');
            let mut paid = search.budget.map(QueryBudget::empty_charge);
            let range = (
                core::ops::Bound::Included(prefix.into_bytes()),
                core::ops::Bound::Excluded(past),
            );
            let since = search.unseen_from;
            let added = search
                .engine
                .adjacency_added_since(range, since, paid.as_mut())?;
            for added in &added {
                let Some(from) = decode_adj_key(&added.key) else {
                    continue;
                };
                // Each relationship is kept in both directions.
                if from.direction != AdjDirection::Out {
                    continue;
                }
                for &member in &added.members {
                    let relationship = (
                        from.edge_type.as_str(),
                        from.node_id,
                        NodeId::from_raw(member),
                    );
                    self.judge(among, relationship, added.commit_ts, search)?;
                }
            }
        }
        Ok(())
    }

    /// As [`Self::by_added_members`], for the relationships whose properties
    /// were written since.
    fn by_written_properties(
        &mut self,
        among: &[usize],
        search: &mut Search<'_>,
    ) -> StorageResult<()> {
        let keys = search
            .engine
            .changed_keys_since(Partition::EdgeProp, search.unseen_from)?;
        for key in &keys {
            search.work(1)?;
            let plain;
            let relationship = match split_discriminated_edgeprop_key(key) {
                Some((edge_type, source, target, _)) => (edge_type, source, target),
                None => {
                    plain = decode_edgeprop_key(key);
                    match &plain {
                        Some((edge_type, source, target)) => (edge_type.as_str(), *source, *target),
                        None => continue,
                    }
                }
            };
            // Of a type no path crosses: not read.
            let sought = among
                .iter()
                .flat_map(|&at| &self.paths[at].0.hops)
                .any(|hop| hop.relationship.is_of(relationship.0));
            if !sought {
                continue;
            }
            if let Some((_, commit_ts)) = search.engine.get_versioned(Partition::EdgeProp, key)? {
                self.judge(among, relationship, commit_ts, search)?;
            }
        }
        Ok(())
    }

    /// Record `relationship`, written by `commit_ts`, when one of the paths
    /// `among` goes through it.
    fn judge(
        &mut self,
        among: &[usize],
        relationship: Relationship<'_>,
        commit_ts: u64,
        search: &mut Search<'_>,
    ) -> StorageResult<()> {
        // An earlier commit changes nothing: a view holding the later one
        // holds this one too.
        if search
            .latest
            .is_some_and(|known| known.commit_ts >= commit_ts)
        {
            return Ok(());
        }
        for &at in among {
            let path = self.paths[at].0;
            for hop in 0..path.hops.len() {
                if self.goes_through(at, hop, relationship, search)? {
                    search.found(UnseenMatch {
                        node: relationship.1,
                        commit_ts,
                    });
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Whether path `at` crosses `relationship` as one of its hop `hop`.
    fn goes_through(
        &mut self,
        at: usize,
        hop: usize,
        relationship: Relationship<'_>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let SoughtHop {
            relationship: wanted,
            length,
            ..
        } = &path.hops[hop];
        search.work(1)?;
        if !wanted.is_of(relationship.0) {
            return Ok(false);
        }
        let place = |side, left, node| Crossed {
            side,
            hop,
            left,
            node,
        };
        // The least a path takes is that the relationship is there.
        let mut there = None;
        for (from, to) in orientations(wanted.crossing, relationship.1, relationship.2) {
            for before in 0..*length.end() {
                if !self.crosses(at, place(Side::Start, before, from), search)? {
                    continue;
                }
                for after in 0..*length.end() - before {
                    if !length.contains(&(before + 1 + after))
                        || !self.crosses(at, place(Side::End, after, to), search)?
                    {
                        continue;
                    }
                    let there = match there {
                        Some(there) => there,
                        None => *there.insert(search.is_there(wanted, relationship)?),
                    };
                    if !there || !needs_route(path) {
                        return Ok(there);
                    }
                    let types = search.types_of(wanted)?;
                    let Some(number) = types.iter().position(|name| name == relationship.0) else {
                        return Ok(false);
                    };
                    let _route = search.reserve_route(path)?;
                    let mut route = Route::along(path);
                    route
                        .crossed
                        .push((hop, number, relationship.1, relationship.2));
                    let back = Way::Hop(place(Side::Start, before, from));
                    let on = Way::Hop(place(Side::End, after, to));
                    if self.follows(at, &mut route, back, Some(on), search)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Whether path `at` leads from `node`, matching at `place`, to its end
    /// at `side`.
    fn leads(
        &mut self,
        at: usize,
        side: Side,
        place: usize,
        node: NodeId,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let Some((hop, next)) = hop_after(path, side, place) else {
            return Ok(true);
        };
        for left in next.length.clone() {
            let from = Crossed {
                side,
                hop,
                left,
                node,
            };
            if self.crosses(at, from, search)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether path `at` leads from the place `from` to its end.
    fn crosses(
        &mut self,
        at: usize,
        from: Crossed,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        if let Some(&known) = self.paths[at].1.get(&from) {
            return Ok(known);
        }
        let leads = self.crosses_unknown(at, from, search)?;
        // A table grown is at most twice what it holds, beside its old one.
        const ENTRY: u64 = 4 * (size_of::<(Crossed, bool)>() as u64 + 1);
        if let Some(held) = &mut self.held {
            held.grow(ENTRY)?;
        }
        self.paths[at].1.insert(from, leads);
        Ok(leads)
    }

    fn crosses_unknown(
        &mut self,
        at: usize,
        from: Crossed,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let Crossed {
            side,
            hop,
            left,
            node,
        } = from;
        search.work(1)?;
        let Some(left) = left.checked_sub(1) else {
            let place = place_after(side, hop);
            let Some(pattern) = path.node_at(place) else {
                return Ok(false);
            };
            return Ok(search.is_node_of(pattern, path.shard_id, node)?
                && self.leads(at, side, place, node, search)?);
        };
        let wanted = &path.hops[hop].relationship;
        for edge_type in search.types_of(wanted)?.iter() {
            for &outgoing in directions(wanted.crossing, side) {
                let key = if outgoing {
                    encode_adj_key_forward(edge_type, node)
                } else {
                    encode_adj_key_reverse(edge_type, node)
                };
                let Some(posting) = search.engine.get(Partition::Adj, &key)? else {
                    continue;
                };
                let _members = search.reserve_members(posting.len())?;
                for &next in decode_posting(&posting)?.as_slice() {
                    search.work(1)?;
                    let next = NodeId::from_raw(next);
                    let to = Crossed {
                        left,
                        node: next,
                        ..from
                    };
                    let ends = if outgoing { (node, next) } else { (next, node) };
                    if self.crosses(at, to, search)?
                        && search.holds_properties(wanted, (edge_type, ends.0, ends.1))?
                    {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

impl<'e> Search<'e> {
    fn found(&mut self, found: UnseenMatch) {
        self.latest = later(self.latest, found);
    }

    /// The types `wanted` can be of: the ones it names, or every one there
    /// is.
    fn types_of<'w>(&mut self, wanted: &'w SoughtRelationship) -> StorageResult<Types<'w>> {
        if !wanted.types.is_empty() {
            return Ok(Types::Named(&wanted.types));
        }
        if let Some(known) = &self.edge_types {
            return Ok(Types::Every(std::rc::Rc::clone(known)));
        }
        let mut names = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, EDGE_TYPE_SCHEMA_KEY_PREFIX)?
        {
            let (key, _) = guard.into_inner()?;
            // `<name>:<revision>`; a name holds no ':'.
            let name = key[EDGE_TYPE_SCHEMA_KEY_PREFIX.len()..]
                .split(|&b| b == b':')
                .next()
                .and_then(|name| core::str::from_utf8(name).ok());
            if let Some(name) = name
                && names.last().is_none_or(|last| last != name)
            {
                names.push(name.to_owned());
            }
        }
        let names: std::rc::Rc<[String]> = names.into();
        self.edge_types = Some(std::rc::Rc::clone(&names));
        Ok(Types::Every(names))
    }

    /// Whether `relationship` is there now and is what `wanted` asks for.
    fn is_there(
        &mut self,
        wanted: &SoughtRelationship,
        relationship: Relationship<'_>,
    ) -> StorageResult<bool> {
        let (edge_type, source, target) = relationship;
        let key = encode_adj_key_forward(edge_type, source);
        let Some(posting) = self.engine.get(Partition::Adj, &key)? else {
            return Ok(false);
        };
        let _members = self.reserve_members(posting.len())?;
        Ok(decode_posting(&posting)?.contains(target.as_raw())
            && self.holds_properties(wanted, relationship)?)
    }

    /// Whether a relationship kept between the pair holds every property
    /// `wanted` asks for by value.
    fn holds_properties(
        &mut self,
        wanted: &SoughtRelationship,
        relationship: Relationship<'_>,
    ) -> StorageResult<bool> {
        Ok(wanted.properties.is_empty() || self.records_holding(wanted, relationship, 1)? == 1)
    }

    /// Whether the pair of `relationship` has more than `crossed` of its
    /// type that `wanted` asks for. Only a type that tells the relationships
    /// of a pair apart keeps more than one; the versions of a temporal one
    /// are one relationship.
    fn has_more_than(
        &mut self,
        crossed: usize,
        wanted: &SoughtRelationship,
        relationship: Relationship<'_>,
    ) -> StorageResult<bool> {
        let edge_type = relationship.0;
        let several = match self.several_per_pair.get(edge_type) {
            Some(&several) => several,
            None => {
                let several = crate::engine::cardinality::load_edge_type(self.engine, edge_type)?
                    .is_some_and(|definition| definition.discriminator().is_some());
                self.several_per_pair.insert(edge_type.to_owned(), several);
                several
            }
        };
        Ok(several && self.records_holding(wanted, relationship, crossed + 1)? > crossed)
    }

    /// How many of the records kept for the pair hold every property
    /// `wanted` asks for by value, counted up to `enough`.
    fn records_holding(
        &mut self,
        wanted: &SoughtRelationship,
        (edge_type, source, target): Relationship<'_>,
        enough: usize,
    ) -> StorageResult<usize> {
        // One that tells it from the others of the pair is kept in its key.
        let named_by = |name: &str, value: &Value, key: &[u8]| {
            let version = match value {
                Value::Int(at) | Value::Timestamp(at) if name == "valid_from" => {
                    Some(encode_temporal_edgeprop_key(edge_type, source, target, *at))
                }
                _ => None,
            };
            version.is_some_and(|version| version == key)
                || encode_discriminated_edgeprop_key(edge_type, source, target, value)
                    .is_some_and(|named| named == key)
        };
        let prefix = encode_edgeprop_key(edge_type, source, target);
        let engine = self.engine;
        let mut holding = 0;
        for guard in engine.prefix_scan(Partition::EdgeProp, &prefix)? {
            let (key, stored) = guard.into_inner()?;
            self.work(1)?;
            let stored = decode_edge_props(&stored).map_err(|e| {
                StorageError::Serialization(format!("relationship properties: {e}"))
            })?;
            let mut all = true;
            for property in &wanted.properties {
                let field = self.field_of(property)?;
                all = match stored.iter().rev().find(|(id, _)| Some(*id) == field) {
                    Some((_, value)) => value.same_value(&property.value),
                    None => named_by(&property.name, &property.value, &key),
                };
                if !all {
                    break;
                }
            }
            holding += usize::from(all);
            if holding == enough {
                break;
            }
        }
        Ok(holding)
    }

    /// Pay for the [`Route`] along `path`.
    fn reserve_route(&self, path: &SoughtPath) -> StorageResult<Option<MemoryCharge<'e>>> {
        let bytes = (path.hops.len() + 1) * size_of::<Option<NodeId>>()
            + most_crossed(path) * size_of::<(usize, usize, NodeId, NodeId)>();
        self.budget
            .map(|budget| budget.reserve(bytes as u64))
            .transpose()
            .map_err(StorageError::Budget)
    }

    /// Pay for a list decoded from `bytes` bytes: each member takes one at
    /// least.
    fn reserve_members(&self, bytes: usize) -> StorageResult<Option<MemoryCharge<'e>>> {
        self.budget
            .map(|budget| budget.reserve((bytes * size_of::<u64>()) as u64))
            .transpose()
            .map_err(StorageError::Budget)
    }
}

/// The nodes `path` runs between when it is one relationship between two the
/// statement had in hand.
fn ends_in_hand(path: &SoughtPath) -> Option<(NodeId, NodeId)> {
    match path.hops.as_slice() {
        [hop] if hop.length == (1..=1) => Some((path.start.itself()?, hop.end.itself()?)),
        _ => None,
    }
}

impl Route {
    fn along(path: &SoughtPath) -> Self {
        Self {
            nodes: vec![None; path.hops.len() + 1],
            crossed: Vec::with_capacity(most_crossed(path)),
        }
    }
}

/// The most relationships a match of `path` crosses.
fn most_crossed(path: &SoughtPath) -> usize {
    path.hops.iter().map(|hop| *hop.length.end() as usize).sum()
}

/// Whether the ways from a place to both ends of `path` can be there with no
/// match through it: a hop of several relationships crosses none of them
/// twice, and a name given at two places is one node.
fn needs_route(path: &SoughtPath) -> bool {
    path.hops
        .iter()
        .any(|hop| *hop.length.end() > 1 || hop.end.earlier_place().is_some())
}

/// The hop of `path` that leaves `place` towards `side`, with its number.
fn hop_after(path: &SoughtPath, side: Side, place: usize) -> Option<(usize, &SoughtHop)> {
    let hop = match side {
        Side::Start => place.checked_sub(1)?,
        Side::End => place,
    };
    Some((hop, path.hops.get(hop)?))
}

/// The place hop `hop` leads to towards `side`.
fn place_after(side: Side, hop: usize) -> usize {
    match side {
        Side::Start => hop,
        Side::End => hop + 1,
    }
}

/// Whether the relationships to cross from a node towards `side` leave it, or
/// come to it: towards the start each is crossed the other way.
fn directions(crossing: Crossing, side: Side) -> &'static [bool] {
    match (crossing, side) {
        (Crossing::Either, _) => &[true, false],
        (Crossing::Along, Side::End) | (Crossing::Against, Side::Start) => &[true],
        _ => &[false],
    }
}

fn asks_for_properties(path: &SoughtPath) -> bool {
    path.hops
        .iter()
        .any(|hop| !hop.relationship.properties.is_empty())
}

/// The pairs `(a, b)` can be when it is crossed `crossing`: each the first
/// and the second of the two sides asked about. Turning a pair round is its
/// own inverse, so this gives the sides of a stored relationship as well as
/// the stored ends of a crossing.
fn orientations(
    crossing: Crossing,
    a: NodeId,
    b: NodeId,
) -> impl Iterator<Item = (NodeId, NodeId)> {
    let along = matches!(crossing, Crossing::Along | Crossing::Either).then_some((a, b));
    let against = matches!(crossing, Crossing::Against | Crossing::Either).then_some((b, a));
    along.into_iter().chain(against)
}
