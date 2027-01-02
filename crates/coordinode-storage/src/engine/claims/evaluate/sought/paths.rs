//! Paths of a sought pattern that changes committed since lie in.

use std::borrow::Cow;
use std::collections::VecDeque;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    AdjDirection, adj_key_prefix, decode_edgeprop_key, encode_adj_key_forward,
    encode_adj_key_reverse, encode_discriminated_edgeprop_key, encode_edgeprop_key,
    encode_temporal_edgeprop_key, split_adj_key, split_discriminated_edgeprop_key,
    temporal_edgeprop_pair_prefix,
};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::EdgeDiscriminator;
use coordinode_core::txn::sought::{Crossing, SoughtHop, SoughtPath, SoughtRelationship};
use rustc_hash::FxHashMap;

use super::super::edge_type::Definition;
use super::super::{PaidPosting, committed_posting, grown_bytes, make_room};
use super::conditions::{Identities, decoded_under};
use super::{Search, UnseenMatch, later, same_content};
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
pub(super) struct Route {
    /// The node at each place named so far, under the first place of its
    /// name.
    pub(super) nodes: Vec<Option<NodeId>>,
    /// The relationships crossed, each with its hop, in the order of the
    /// path.
    pub(super) crossed: VecDeque<(usize, Step)>,
    /// Of each hop, whether the relationships of one pair are told apart in
    /// it ([`tells_apart`]).
    told_apart: Vec<bool>,
}

/// A relationship crossed.
#[derive(Clone)]
pub(super) struct Step {
    pub(super) of: std::rc::Rc<KnownType>,
    pub(super) source: NodeId,
    pub(super) target: NodeId,
    /// What tells it from the others of its pair and type, as its key ends;
    /// `None` when the type keeps one between a pair, or it does not matter
    /// which one is crossed.
    pub(super) instance: Option<std::rc::Rc<[u8]>>,
}

impl Step {
    pub(super) fn relationship(&self) -> Relationship<'_> {
        (&self.of.name, self.source, self.target)
    }

    fn is(&self, other: &Self) -> bool {
        // A type is loaded once.
        std::rc::Rc::ptr_eq(&self.of, &other.of)
            && (self.source, self.target) == (other.source, other.target)
            && self.instance == other.instance
    }
}

/// A relationship type as far as crossing one of it goes.
pub(super) struct KnownType {
    pub(super) name: std::rc::Rc<str>,
    /// The property a key of the type ends with.
    pub(super) identity: Option<EdgeDiscriminator>,
    /// What the key tells apart are versions of one relationship.
    pub(super) has_versions: bool,
}

/// The names of every relationship type, with what pays for them.
pub(super) struct TypeNames<'e> {
    names: Vec<String>,
    _paid: Option<MemoryCharge<'e>>,
}

/// The types a relationship can be of.
enum Types<'w, 'e> {
    Named(&'w [String]),
    Every(std::rc::Rc<TypeNames<'e>>),
}

impl core::ops::Deref for Types<'_, '_> {
    type Target = [String];

    fn deref(&self) -> &[String] {
        match self {
            Self::Named(names) => names,
            Self::Every(every) => &every.names,
        }
    }
}

/// The sought paths, with what is known of the way from each place to an
/// end. A place is walked once, so a path is decided in as many steps as the
/// relationships within its reach, whatever number of routes they make.
///
/// That a way leads to an end from each side decides a path whose nodes are
/// all named apart, whose hops cross one relationship each and none another's,
/// and that asks for no value of it by another. In any other
/// ([`needs_route`]) the two ways can cross one relationship twice, meet a
/// name at two nodes or hold values that do not go together: there it only
/// rules out, and one route is followed to see that the path is there.
pub(super) struct Paths<'s> {
    paths: Vec<(&'s SoughtPath, FxHashMap<Crossed, bool>)>,
    /// Pays for what is remembered.
    held: Option<MemoryCharge<'s>>,
}

/// A relationship that changed: its type, source and target.
pub(super) type Relationship<'a> = (&'a str, NodeId, NodeId);

impl<'s> Paths<'s> {
    pub(super) fn new(
        paths: impl Iterator<Item = &'s SoughtPath>,
        budget: Option<&'s QueryBudget>,
    ) -> StorageResult<Self> {
        let mut held = budget.map(QueryBudget::empty_charge);
        let mut listed = Vec::new();
        for path in paths {
            make_room(&mut listed, &mut held)?;
            listed.push((path, FxHashMap::default()));
        }
        Ok(Self {
            paths: listed,
            held,
        })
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
                None => {
                    make_room(&mut anywhere, &mut self.held)?;
                    anywhere.push(at);
                }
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
    /// goes: over no relationship twice, with one node for each name, and
    /// with values that meet the conditions.
    fn follows(
        &mut self,
        at: usize,
        route: &mut Route,
        way: Way,
        rest: Option<Way>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        match way {
            Way::Hop(from) => self.follows_hop(at, route, from, rest, search),
            Way::From { side, place, node } => {
                self.follows_place(at, route, (side, place, node), rest, search)
            }
        }
    }

    /// [`Self::follows`] from `node` at the `place` reached going to `side`.
    fn follows_place(
        &mut self,
        at: usize,
        route: &mut Route,
        (side, place, node): (Side, usize, NodeId),
        rest: Option<Way>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let Some(pattern) = path.node_at(place) else {
            return Ok(false);
        };
        let named = pattern.earlier_place().unwrap_or(place);
        let known = route.nodes[named];
        if known.is_some_and(|known| known != node) {
            return Ok(false);
        }
        route.nodes[named] = Some(node);
        let follows = match (hop_after(path, side, place), rest) {
            (None, Some(rest)) => self.follows(at, route, rest, None, search)?,
            (None, None) => search.meets_conditions(path, route)?,
            (Some((hop, next)), _) => {
                let mut follows = false;
                for left in next.length.clone() {
                    let from = Crossed {
                        side,
                        hop,
                        left,
                        node,
                    };
                    follows = self.follows_hop(at, route, from, rest, search)?;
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
        Ok(follows)
    }

    /// [`Self::follows`] from within a hop, over each relationship it can
    /// cross next.
    fn follows_hop(
        &mut self,
        at: usize,
        route: &mut Route,
        from: Crossed,
        rest: Option<Way>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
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
        for edge_type in types.iter() {
            let known = search.known_type(edge_type)?;
            for &outgoing in directions(wanted.crossing, side) {
                let key = if outgoing {
                    encode_adj_key_forward(edge_type, node)
                } else {
                    encode_adj_key_reverse(edge_type, node)
                };
                let (_paid, members) = search.committed_posting(&key)?;
                for &next in members.as_slice() {
                    search.work(1)?;
                    let next = NodeId::from_raw(next);
                    let (source, target) = if outgoing { (node, next) } else { (next, node) };
                    let to = Crossed {
                        left,
                        node: next,
                        ..from
                    };
                    if !self.crosses(at, to, search)? {
                        continue;
                    }
                    if self.crosses_over(at, route, (&known, source, target), to, rest, search)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Whether the route goes on over a relationship of the type `known` from
    /// `source` to `target` that it has not crossed yet, then from `to`.
    fn crosses_over(
        &mut self,
        at: usize,
        route: &mut Route,
        (known, source, target): (&std::rc::Rc<KnownType>, NodeId, NodeId),
        to: Crossed,
        rest: Option<Way>,
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let Crossed { side, hop, .. } = to;
        let wanted = &self.paths[at].0.hops[hop].relationship;
        let told_apart = route.told_apart[hop];
        let (instances, _instances) =
            search.instances(wanted, known, (source, target), told_apart)?;
        for instance in instances {
            let step = Step {
                of: std::rc::Rc::clone(known),
                source,
                target,
                instance,
            };
            if route.crossed.iter().any(|(_, crossed)| crossed.is(&step)) {
                continue;
            }
            match side {
                Side::Start => route.crossed.push_front((hop, step)),
                Side::End => route.crossed.push_back((hop, step)),
            }
            let follows = self.follows_hop(at, route, to, rest, search);
            // Whatever it found, the step goes before what pays for it.
            match side {
                Side::Start => route.crossed.pop_front(),
                Side::End => route.crossed.pop_back(),
            };
            if follows? {
                return Ok(true);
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
        for (number, hop) in path.hops.iter().enumerate() {
            let asks_for_properties = asks_for_properties_of(path, number);
            let types = search.types_of(&hop.relationship)?;
            for edge_type in types.iter() {
                for (source, target) in orientations(hop.relationship.crossing, from, to) {
                    let relationship = (edge_type.as_str(), source, target);
                    search.work(1)?;
                    let mut commit_ts = search.posted_since(relationship)?;
                    if asks_for_properties {
                        commit_ts = commit_ts.max(search.described_since(relationship)?);
                    }
                    if let Some(commit_ts) = commit_ts
                        && self.goes_through(at, number, relationship, search)?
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
            for edge_type in &hop.relationship.types {
                make_room(&mut types, &mut self.held)?;
                types.push(edge_type);
            }
        }
        if any {
            types.clear();
        }
        types.sort_unstable();
        types.dedup();
        let every = any.then(|| b"adj:".to_vec());
        let named = types
            .iter()
            .map(|edge_type| adj_key_prefix(edge_type, AdjDirection::Out));
        for prefix in every.into_iter().chain(named) {
            // The first key past the prefix: ';' follows ':'.
            let mut past = prefix.clone();
            past.pop();
            past.push(b';');
            let mut paid = search.budget.map(QueryBudget::empty_charge);
            let range = (
                core::ops::Bound::Included(prefix),
                core::ops::Bound::Excluded(past),
            );
            let since = search.unseen_from;
            let added = search
                .engine
                .adjacency_added_since(range, since, paid.as_mut())?;
            for added in &added {
                // Each relationship is kept in both directions.
                let Some((edge_type, AdjDirection::Out, source)) = split_adj_key(&added.key) else {
                    continue;
                };
                for &member in &added.members {
                    let relationship = (&*edge_type, source, NodeId::from_raw(member));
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
        // Kept with what pays for them, which goes after them.
        let keys = search.changed_keys(Partition::EdgeProp)?;
        for key in &keys.0 {
            search.work(1)?;
            let (edge_type, source, target) = match split_discriminated_edgeprop_key(key) {
                Some((edge_type, source, target, _)) => (edge_type, source, target),
                None => match decode_edgeprop_key(key) {
                    Some((edge_type, source, target)) => (Cow::Owned(edge_type), source, target),
                    None => continue,
                },
            };
            let relationship = (&*edge_type, source, target);
            // Of a type no path crosses: not read.
            let sought = among
                .iter()
                .flat_map(|&at| &self.paths[at].0.hops)
                .any(|hop| hop.relationship.is_of(relationship.0));
            if !sought {
                continue;
            }
            if let Some(commit_ts) = search.engine.record_version(Partition::EdgeProp, key)? {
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
                    let back = Way::Hop(place(Side::Start, before, from));
                    let on = Way::Hop(place(Side::End, after, to));
                    if self.routes_over(at, hop, relationship, (back, on), search)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Whether a route crosses `relationship` in `hop`, leading `back` to
    /// the start of the path and `on` to its end.
    fn routes_over(
        &mut self,
        at: usize,
        hop: usize,
        (edge_type, source, target): Relationship<'_>,
        (back, on): (Way, Way),
        search: &mut Search<'_>,
    ) -> StorageResult<bool> {
        let path = self.paths[at].0;
        let _route = search.reserve_route(path)?;
        let mut route = Route::along(path);
        let known = search.known_type(edge_type)?;
        let told_apart = route.told_apart[hop];
        let wanted = &path.hops[hop].relationship;
        let (instances, _instances) =
            search.instances(wanted, &known, (source, target), told_apart)?;
        for instance in instances {
            let step = Step {
                of: std::rc::Rc::clone(&known),
                source,
                target,
                instance,
            };
            route.crossed.push_back((hop, step));
            let follows = self.follows(at, &mut route, back, Some(on), search);
            // Whatever it found, the step goes before what pays for it.
            route.crossed.pop_back();
            if follows? {
                return Ok(true);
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
                let (_paid, members) = search.committed_posting(&key)?;
                for &next in members.as_slice() {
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

    /// The neighbours the adjacency `key` holds as committed now, none where
    /// there is no such row, with what pays for them.
    fn committed_posting(&self, key: &[u8]) -> StorageResult<PaidPosting<'e>> {
        committed_posting(self.engine, key, self.budget)
    }

    /// The types `wanted` can be of: the ones it names, or every one there
    /// is.
    fn types_of<'w>(&mut self, wanted: &'w SoughtRelationship) -> StorageResult<Types<'w, 'e>> {
        if !wanted.types.is_empty() {
            return Ok(Types::Named(&wanted.types));
        }
        if let Some(known) = &self.edge_types {
            return Ok(Types::Every(std::rc::Rc::clone(known)));
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let every = std::rc::Rc::new(TypeNames {
            names: crate::engine::metadata::edge_type_names(self.engine, paid.as_mut())?,
            _paid: paid,
        });
        self.edge_types = Some(std::rc::Rc::clone(&every));
        Ok(Types::Every(every))
    }

    /// When the adjacency from its source took `relationship` in since the
    /// view; `None` when it did not.
    fn posted_since(
        &mut self,
        (edge_type, source, target): Relationship<'_>,
    ) -> StorageResult<Option<u64>> {
        let since = self.unseen_from;
        let key = encode_adj_key_forward(edge_type, source);
        if !self
            .engine
            .written_since_snapshot(Partition::Adj, &key, since)?
        {
            return Ok(None);
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let range = (
            core::ops::Bound::Included(key.clone()),
            core::ops::Bound::Included(key),
        );
        let added = self
            .engine
            .adjacency_added_since(range, since, paid.as_mut())?;
        Ok(added
            .iter()
            .filter(|added| added.members.contains(&target.as_raw()))
            .map(|added| added.commit_ts)
            .max())
    }

    /// When a record of `relationship` was written last since the view: that
    /// of the pair, or one of its instances beneath its key.
    fn described_since(
        &mut self,
        (edge_type, source, target): Relationship<'_>,
    ) -> StorageResult<Option<u64>> {
        let mut latest = None;
        let prefix = encode_edgeprop_key(edge_type, source, target);
        for guard in self.engine.prefix_scan(Partition::EdgeProp, &prefix)? {
            let key = guard.key()?;
            self.work(1)?;
            if self
                .engine
                .written_since_snapshot(Partition::EdgeProp, &key, self.unseen_from)?
                && let Some(written) = self.engine.record_version(Partition::EdgeProp, &key)?
            {
                latest = latest.max(Some(written));
            }
        }
        Ok(latest)
    }

    /// Whether `relationship` is there now and is what `wanted` asks for.
    fn is_there(
        &mut self,
        wanted: &SoughtRelationship,
        relationship: Relationship<'_>,
    ) -> StorageResult<bool> {
        let (edge_type, source, target) = relationship;
        let key = encode_adj_key_forward(edge_type, source);
        let there = {
            let (_paid, members) = self.committed_posting(&key)?;
            members.contains(target.as_raw())
        };
        Ok(there && self.holds_properties(wanted, relationship)?)
    }

    /// Whether a relationship kept between the pair holds every property
    /// `wanted` asks for by value.
    fn holds_properties(
        &mut self,
        wanted: &SoughtRelationship,
        relationship: Relationship<'_>,
    ) -> StorageResult<bool> {
        if wanted.properties.is_empty() {
            return Ok(true);
        }
        let (edge_type, source, target) = relationship;
        let prefix = encode_edgeprop_key(edge_type, source, target);
        for guard in self.engine.prefix_scan(Partition::EdgeProp, &prefix)? {
            let (key, stored) = guard.into_inner()?;
            self.work(1)?;
            let mut paid = self.budget.map(QueryBudget::empty_charge);
            let stored = decoded_under(&stored, &mut paid)?;
            if self.record_holds(wanted, relationship, &key, &stored)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The relationships of the type `known` between the pair that `wanted`
    /// asks for: each by itself when they are to be `told_apart` and the type
    /// keeps several, else one for all of them. What is returned beside them
    /// pays for them.
    fn instances(
        &mut self,
        wanted: &SoughtRelationship,
        known: &KnownType,
        (source, target): (NodeId, NodeId),
        told_apart: bool,
    ) -> StorageResult<(Identities, Option<MemoryCharge<'e>>)> {
        let relationship = (&*known.name, source, target);
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        // The versions of a temporal relationship are one.
        if !told_apart || known.has_versions || known.identity.is_none() {
            let mut found: Identities = Vec::new();
            if self.holds_properties(wanted, relationship)? {
                make_room(&mut found, &mut paid)?;
                found.push(None);
            }
            return Ok((found, paid));
        }
        // The two counts beside the bytes of each.
        const SHARED: usize = 2 * size_of::<usize>();
        let mut found: Identities = Vec::new();
        let pair = temporal_edgeprop_pair_prefix(&known.name, source, target);
        for guard in self.engine.prefix_scan(Partition::EdgeProp, &pair)? {
            let (key, stored) = guard.into_inner()?;
            self.work(1)?;
            if !wanted.properties.is_empty() {
                let mut paid = self.budget.map(QueryBudget::empty_charge);
                let stored = decoded_under(&stored, &mut paid)?;
                if !self.record_holds(wanted, relationship, &key, &stored)? {
                    continue;
                }
            }
            let identity = &key[pair.len()..];
            make_room(&mut found, &mut paid)?;
            if let Some(paid) = &mut paid {
                let entry = (SHARED + identity.len()).next_multiple_of(align_of::<usize>());
                paid.grow(entry as u64)?;
            }
            found.push(Some(identity.into()));
        }
        Ok((found, paid))
    }

    /// The relationship type `name`, loaded once.
    fn known_type(&mut self, name: &str) -> StorageResult<std::rc::Rc<KnownType>> {
        if let Some(known) = self.known_types.get(name) {
            return Ok(std::rc::Rc::clone(known));
        }
        let definition = Definition::of(self.engine, None, name, self.budget)?;
        let definition = definition.as_ref().map(|definition| &definition.schema);
        let identity = definition.and_then(|definition| definition.discriminator());
        // The two counts of each of the shared parts.
        const SHARED: usize = 4 * size_of::<usize>();
        let texts = name.len() + identity.map_or(0, |identity| identity.column.len());
        self.closures.keep(
            grown_bytes::<(std::rc::Rc<str>, std::rc::Rc<KnownType>)>()
                + (size_of::<KnownType>() + SHARED + texts) as u64,
        )?;
        let name: std::rc::Rc<str> = name.into();
        let known = std::rc::Rc::new(KnownType {
            name: std::rc::Rc::clone(&name),
            identity: identity.cloned(),
            has_versions: definition.is_some_and(|definition| definition.is_start_identified()),
        });
        self.known_types.insert(name, std::rc::Rc::clone(&known));
        Ok(known)
    }

    /// Whether the record under `key`, with the properties `stored`, holds
    /// every property `wanted` asks for by value.
    pub(super) fn record_holds(
        &mut self,
        wanted: &SoughtRelationship,
        (edge_type, source, target): Relationship<'_>,
        key: &[u8],
        stored: &[(u32, Value)],
    ) -> StorageResult<bool> {
        // One that tells it from the others of the pair is kept in its key.
        let named_by = |name: &str, value: &Value| {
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
        for property in &wanted.properties {
            let field = self.field_of(property)?;
            let holds = match stored.iter().rev().find(|(id, _)| Some(*id) == field) {
                Some((_, value)) => same_content(value, &property.value, &[], self.budget)?,
                None => named_by(&property.name, &property.value),
            };
            if !holds {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Pay for the [`Route`] along `path`.
    fn reserve_route(&self, path: &SoughtPath) -> StorageResult<Option<MemoryCharge<'e>>> {
        let bytes = (path.hops.len() + 1) * size_of::<Option<NodeId>>()
            + most_crossed(path) * size_of::<(usize, Step)>()
            + path.hops.len();
        self.budget
            .map(|budget| budget.reserve(bytes as u64))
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
            crossed: VecDeque::with_capacity(most_crossed(path)),
            told_apart: (0..path.hops.len())
                .map(|hop| tells_apart(path, hop))
                .collect(),
        }
    }
}

/// The most relationships a match of `path` crosses.
fn most_crossed(path: &SoughtPath) -> usize {
    path.hops.iter().map(|hop| *hop.length.end() as usize).sum()
}

/// Whether the ways from a place to both ends of `path` can be there with no
/// match through it: no relationship is crossed twice, a name given at two
/// places is one node, and a value asked for by another is that of the same
/// match.
fn needs_route(path: &SoughtPath) -> bool {
    !path.conditions.is_empty()
        || path
            .hops
            .iter()
            .enumerate()
            .any(|(number, hop)| hop.end.earlier_place().is_some() || can_meet_again(path, number))
}

/// Whether a relationship crossed in hop `hop` can be met again on the way.
fn can_meet_again(path: &SoughtPath, hop: usize) -> bool {
    let types = |hop: usize| &path.hops[hop].relationship.types;
    *path.hops[hop].length.end() > 1
        || (0..path.hops.len()).any(|other| {
            // No type named is any type.
            other != hop
                && (types(hop).is_empty()
                    || types(other).is_empty()
                    || types(hop).iter().any(|name| types(other).contains(name)))
        })
}

/// Whether it matters which of the relationships of one pair and type hop
/// `hop` crosses.
fn tells_apart(path: &SoughtPath, hop: usize) -> bool {
    can_meet_again(path, hop) || is_read(path, hop)
}

/// Whether a condition reads the relationships of hop `hop`.
fn is_read(path: &SoughtPath, hop: usize) -> bool {
    let mut parts = path.conditions.iter().flat_map(|c| c.parts());
    parts.any(|part| part.hop() == Some(hop))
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
    (0..path.hops.len()).any(|hop| asks_for_properties_of(path, hop))
}

fn asks_for_properties_of(path: &SoughtPath, hop: usize) -> bool {
    !path.hops[hop].relationship.properties.is_empty() || is_read(path, hop)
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
