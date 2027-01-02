//! Regular expressions a statement matches whole texts with, in memory its
//! budget pays for before it is taken.
//!
//! A pattern becomes an automaton once. A text is then searched with a cache
//! of the automaton's states that grows as the text brings new ones: its
//! growth is paid for a few bytes of the text ahead. Where the budget has no
//! room for that, the automaton is walked without the cache, slower and in
//! memory of a size known beforehand.

use std::sync::Arc;

use coordinode_core::budget::{
    BatchedWork, BudgetStop, CHECK_EVERY, MemoryCharge, QueryBudget, QueryCharge,
};
use regex_automata::Anchored;
use regex_automata::hybrid::dfa;
use regex_automata::nfa::thompson::{NFA, State, WhichCaptures};
use regex_automata::util::{primitives::StateID, start};
use regex_syntax::hir::{Hir, Look};

use super::eval::EvalError;

/// What building takes for characters of more than one byte, whatever the
/// size of the automaton: tables the library makes at once.
const WIDE_CHARACTERS: u64 = 384 << 10;

/// The size of the automaton tried first, in bytes. One that does not fit is
/// tried again in twice as much.
const FIRST_SIZE: usize = 4 << 10;

/// What the growth of a search's cache is paid for ahead, in bytes, unless
/// one state alone takes more.
const AHEAD: u64 = 16 << 10;

/// What pays for a pattern: the evaluation that made it, or the statement
/// that keeps it for its next rows.
pub(crate) enum Paid<'b> {
    Evaluation(MemoryCharge<'b>),
    Statement(&'b mut QueryCharge),
}

impl Paid<'_> {
    fn grow(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        match self {
            Self::Evaluation(charge) => charge.grow(bytes),
            Self::Statement(charge) => charge.grow(bytes),
        }
    }

    /// Holds no less than `bytes`.
    fn cover(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        let held = match self {
            Self::Evaluation(charge) => charge.bytes(),
            Self::Statement(charge) => charge.bytes(),
        };
        if bytes > held {
            self.grow(bytes - held)?;
        }
        Ok(())
    }
}

/// A pattern made ready to be searched with.
pub(crate) struct Pattern {
    nfa: NFA,
    /// `None` when the pattern can only be walked without a cache.
    lazy: Option<dfa::DFA>,
}

impl Pattern {
    /// `pattern` as an automaton that covers a whole text, `None` when it is
    /// not a regular expression. `budget` pays for making it, and `paid` for
    /// what stays.
    ///
    /// # Errors
    ///
    /// The budget has no room for it, the statement was stopped, which is
    /// looked at between the parts of the work, or no automaton of any size
    /// can be made of it.
    pub(crate) fn new(
        pattern: &str,
        budget: &QueryBudget,
        paid: &mut Paid<'_>,
    ) -> Result<Option<Self>, EvalError> {
        budget.check()?;
        let mut making = budget.reserve(reading_bytes(pattern))?;
        let read = regex_syntax::parse(pattern);
        budget.check()?;
        let Ok(read) = read else {
            return Ok(None);
        };
        // Read apart from its end, so that the pattern cannot close a group
        // it did not open. Its start is where every search is anchored.
        let whole = Hir::concat(vec![read, Hir::look(Look::End)]);
        if has_wide_characters(pattern) {
            making.grow(WIDE_CHARACTERS)?;
        }
        let mut size = FIRST_SIZE;
        let nfa = loop {
            // The automaton as it is built and as it is kept, each a list
            // that is copied to grow.
            let _attempt = budget.reserve(6 * size as u64)?;
            let config = NFA::config()
                .which_captures(WhichCaptures::None)
                .nfa_size_limit(Some(size));
            match NFA::compiler().configure(config).build_from_hir(&whole) {
                Ok(nfa) => {
                    paid.grow(nfa.memory_usage() as u64 + 1024)?;
                    break nfa;
                }
                // Too large for this size: the budget says when to stop.
                Err(e) if e.size_limit().is_some() => size *= 2,
                Err(e) => return Err(EvalError::PatternNotBuilt(e.to_string())),
            }
            budget.check()?;
        };
        budget.check()?;
        let config = dfa::DFA::config()
            // A text with other than ASCII at a word boundary ends in a
            // state that says so, and is walked without the cache.
            .unicode_word_boundary(true)
            .skip_cache_capacity_check(true);
        let lazy = dfa::DFA::builder()
            .configure(config)
            .build_from_nfa(nfa.clone())
            .ok();
        budget.check()?;
        Ok(Some(Self { nfa, lazy }))
    }

    /// Whether the pattern covers `text` from its start to its end.
    ///
    /// # Errors
    ///
    /// The budget has no room for the search, or the statement was stopped.
    pub(crate) fn covers(
        &self,
        text: &str,
        search: &mut Search,
        paid: &mut Paid<'_>,
        work: &mut BatchedWork<'_>,
    ) -> Result<bool, BudgetStop> {
        let states = self.nfa.states().len() as u64;
        // Two lists of states and a mark for each.
        let walk_bytes = states * (2 * size_of::<StateID>() + size_of::<bool>()) as u64;
        if let (Some(lazy), false) = (&self.lazy, search.no_room) {
            let beside = search.walk.as_ref().map_or(0, |_| walk_bytes);
            match self.covers_cached(lazy, text, &mut search.cached, (paid, beside), work)? {
                Cached::Answer(covers) => return Ok(covers),
                Cached::Unanswered => {}
                Cached::NoRoom => {
                    search.no_room = true;
                    // What paid for it pays for the walk below.
                    search.cached = None;
                }
            }
        }
        let walk = match &mut search.walk {
            Some(walk) => walk,
            none => {
                paid.cover(search.cached.as_ref().map_or(0, |c| c.paid) + walk_bytes)?;
                none.insert(Walk::over(&self.nfa))
            }
        };
        walk.covers(&self.nfa, text.as_bytes(), work)
    }

    /// [`Self::covers`] with the cache. `paid` pays for `beside` bytes that
    /// are not the cache's as well.
    fn covers_cached(
        &self,
        lazy: &dfa::DFA,
        text: &str,
        cached: &mut Option<Cache>,
        (paid, beside): (&mut Paid<'_>, u64),
        work: &mut BatchedWork<'_>,
    ) -> Result<Cached, BudgetStop> {
        let states = self.nfa.states().len() as u64;
        let row = 4 << lazy.byte_classes().stride2();
        // A state of the cache: its row, its places in a list and a map, all
        // three copied to grow, and the states of the automaton it is.
        let state = 3 * (row + 64) + 32 + 5 * states;
        let block = (AHEAD / state).clamp(1, CHECK_EVERY);
        // What a cache holds from the start: its first rows and two sets of
        // the automaton's states.
        let first = 1024 + 48 * states + 8 * state;
        let cached = match cached {
            Some(cached) => cached,
            none => {
                if !has_room(paid.cover(beside + first))? {
                    return Ok(Cached::NoRoom);
                }
                none.insert(Cache {
                    states: lazy.create_cache(),
                    paid: first,
                })
            }
        };
        let Cache {
            states: cache,
            paid: covered,
        } = cached;
        let mut at = {
            let start = start::Config::new().anchored(Anchored::Yes);
            match lazy.start_state(cache, &start) {
                Ok(at) => at,
                Err(_) => return Ok(Cached::Unanswered),
            }
        };
        for bytes in text.as_bytes().chunks(block as usize) {
            work.add(bytes.len() as u64)?;
            // A list or a map holds up to three times what it says while it
            // grows. What was paid stays: an emptied cache keeps its room.
            let ahead = first + 3 * cache.memory_usage() as u64 + (block + 1) * state;
            if ahead > *covered {
                if !has_room(paid.cover(beside + ahead))? {
                    return Ok(Cached::NoRoom);
                }
                *covered = ahead;
            }
            for byte in bytes {
                at = match lazy.next_state(cache, at, *byte) {
                    Ok(next) => next,
                    Err(_) => return Ok(Cached::Unanswered),
                };
                if at.is_tagged() {
                    if at.is_dead() {
                        return Ok(Cached::Answer(false));
                    }
                    if at.is_quit() {
                        return Ok(Cached::Unanswered);
                    }
                }
            }
        }
        Ok(match lazy.next_eoi_state(cache, at) {
            Ok(end) => Cached::Answer(end.is_match()),
            Err(_) => Cached::Unanswered,
        })
    }
}

/// `false` when the budget has no room, any other stop as it is.
fn has_room(paid: Result<(), BudgetStop>) -> Result<bool, BudgetStop> {
    match paid {
        Ok(()) => Ok(true),
        Err(BudgetStop::Memory { .. }) => Ok(false),
        Err(stop) => Err(stop),
    }
}

/// What a search with the cache came to.
enum Cached {
    Answer(bool),
    /// The cache cannot tell of this text.
    Unanswered,
    /// The budget has no room for the cache.
    NoRoom,
}

/// The states met so far.
struct Cache {
    states: dfa::Cache,
    /// What was paid for them, of the search's charge.
    paid: u64,
}

/// A walk of the automaton over a text without the cache. Whether the whole
/// text is covered does not depend on which way through the pattern came
/// first, so the states it may be in are a set, and no captures are kept.
struct Walk {
    /// The states before the character at hand, each once.
    current: Vec<StateID>,
    /// The states after it.
    next: Vec<StateID>,
    /// Whether a state is in the list being made.
    listed: Vec<bool>,
}

impl Walk {
    /// Lists that hold every state of `nfa` and never grow.
    fn over(nfa: &NFA) -> Self {
        let states = nfa.states().len();
        Self {
            current: Vec::with_capacity(states),
            next: Vec::with_capacity(states),
            listed: vec![false; states],
        }
    }

    /// Whether `nfa` covers `text`. The states looked at are counted at
    /// every byte, so the walk is stopped between any two.
    fn covers(
        &mut self,
        nfa: &NFA,
        text: &[u8],
        work: &mut BatchedWork<'_>,
    ) -> Result<bool, BudgetStop> {
        // A walk that ended early left its lists as they were.
        self.current.clear();
        self.next.clear();
        self.listed.fill(false);
        list(nfa.start_anchored(), &mut self.current, &mut self.listed);
        for (at, byte) in text.iter().enumerate() {
            self.follow(nfa, text, at);
            work.add(1 + self.current.len() as u64)?;
            if self.current.is_empty() {
                return Ok(false);
            }
            for state in &self.current {
                self.listed[*state] = false;
            }
            for state in &self.current {
                let next = match nfa.state(*state) {
                    State::ByteRange { trans } => trans.matches_byte(*byte).then_some(trans.next),
                    State::Sparse(ranges) => ranges.matches_byte(*byte),
                    State::Dense(table) => table.matches_byte(*byte),
                    _ => None,
                };
                if let Some(next) = next {
                    list(next, &mut self.next, &mut self.listed);
                }
            }
            core::mem::swap(&mut self.current, &mut self.next);
            self.next.clear();
        }
        self.follow(nfa, text, text.len());
        work.add(1 + self.current.len() as u64)?;
        let ends = |state: &StateID| matches!(nfa.state(*state), State::Match { .. });
        Ok(self.current.iter().any(ends))
    }

    /// Lists the states reached from the current ones without a character,
    /// at the place `at` of `text`.
    fn follow(&mut self, nfa: &NFA, text: &[u8], at: usize) {
        let (current, listed) = (&mut self.current, &mut self.listed);
        let mut followed = 0;
        while let Some(state) = current.get(followed) {
            followed += 1;
            match nfa.state(*state) {
                State::Look { look, next } => {
                    if nfa.look_matcher().matches(*look, text, at) {
                        list(*next, current, listed);
                    }
                }
                State::Union { alternates } => {
                    for next in alternates {
                        list(*next, current, listed);
                    }
                }
                State::BinaryUnion { alt1, alt2 } => {
                    list(*alt1, current, listed);
                    list(*alt2, current, listed);
                }
                State::Capture { next, .. } => list(*next, current, listed),
                State::ByteRange { .. }
                | State::Sparse(_)
                | State::Dense(_)
                | State::Fail
                | State::Match { .. } => {}
            }
        }
    }
}

/// Adds `state` to `states` unless it is there.
fn list(state: StateID, states: &mut Vec<StateID>, listed: &mut [bool]) {
    if !core::mem::replace(&mut listed[state], true) {
        states.push(state);
    }
}

/// What searches with one pattern keep between texts.
#[derive(Default)]
pub(crate) struct Search {
    cached: Option<Cache>,
    /// Whether the budget had no room for a cache: it is not tried again.
    no_room: bool,
    walk: Option<Walk>,
}

/// What a search with a kept pattern left for the next one.
struct Idle {
    search: Search,
    /// Pays for `search`.
    charge: QueryCharge,
    /// Work not handed to the budget yet, less than a batch: a search of a
    /// short text costs no update of the shared count. What the last rows
    /// leave is dropped with the statement, whose rows are counted apart.
    pending: u64,
    /// The one left before it: they hang on each other, so that keeping them
    /// allocates nothing beside themselves.
    next: Option<Box<Idle>>,
    /// Pays for this record.
    _own: QueryCharge,
}

/// A pattern the statement keeps for its next rows.
pub(crate) struct Kept {
    pattern: Pattern,
    /// Each taken while a search runs: as many as ran beside each other.
    idle: parking_lot::Mutex<Option<Box<Idle>>>,
    /// Pays for the pattern.
    held: QueryCharge,
}

impl Kept {
    /// `pattern` for the statement of `budget`, `None` when it is not a
    /// regular expression.
    ///
    /// # Errors
    ///
    /// See [`Pattern::new`].
    pub(crate) fn new(
        pattern: &str,
        budget: &Arc<QueryBudget>,
    ) -> Result<Option<Arc<Self>>, EvalError> {
        let mut held = budget.hold_for_query(size_of::<Self>() as u64)?;
        let made = Pattern::new(pattern, budget, &mut Paid::Statement(&mut held))?;
        Ok(made.map(|pattern| {
            Arc::new(Self {
                pattern,
                idle: parking_lot::Mutex::new(None),
                held,
            })
        }))
    }

    /// What an earlier search left, or a new record of one.
    fn take_idle(&self) -> Result<Box<Idle>, BudgetStop> {
        let mut last = self.idle.lock();
        if let Some(mut idle) = last.take() {
            *last = idle.next.take();
            return Ok(idle);
        }
        drop(last);
        let mut own = self.held.empty_like();
        own.grow(size_of::<Idle>() as u64)?;
        Ok(Box::new(Idle {
            search: Search::default(),
            charge: self.held.empty_like(),
            pending: 0,
            next: None,
            _own: own,
        }))
    }

    /// See [`Pattern::covers`].
    pub(crate) fn covers(&self, text: &str, budget: &QueryBudget) -> Result<bool, BudgetStop> {
        let mut idle = self.take_idle()?;
        let mut work = BatchedWork::resumed(budget, idle.pending);
        let covers = self.pattern.covers(
            text,
            &mut idle.search,
            &mut Paid::Statement(&mut idle.charge),
            &mut work,
        )?;
        idle.pending = work.pause();
        let mut last = self.idle.lock();
        idle.next = last.take();
        *last = Some(idle);
        Ok(covers)
    }
}

/// Whether `pattern`, made for this one text, covers it. One that is not a
/// regular expression covers nothing.
///
/// # Errors
///
/// See [`Pattern::new`].
pub(crate) fn covers_once(
    text: &str,
    pattern: &str,
    budget: &QueryBudget,
) -> Result<bool, EvalError> {
    let mut paid = Paid::Evaluation(budget.empty_charge());
    let Some(pattern) = Pattern::new(pattern, budget, &mut paid)? else {
        return Ok(false);
    };
    let mut searching = Paid::Evaluation(budget.empty_charge());
    let mut work = BatchedWork::new(budget);
    let covers = pattern.covers(text, &mut Search::default(), &mut searching, &mut work)?;
    work.finish()?;
    Ok(covers)
}

/// What reading `pattern` may take: its tree, and the ranges of the classes
/// in it, of which one that ignores case has many more.
fn reading_bytes(pattern: &str) -> u64 {
    let classes = pattern
        .bytes()
        .filter(|b| matches!(b, b'\\' | b'['))
        .count() as u64;
    let class = if pattern.contains("(?") {
        128 << 10
    } else {
        16 << 10
    };
    (4 << 10) + 512 * pattern.len() as u64 + class * classes
}

/// Whether some part of `pattern` may match a character of several bytes.
fn has_wide_characters(pattern: &str) -> bool {
    !pattern.is_ascii() || pattern.contains(['\\', '[', '.']) || pattern.contains("(?")
}

#[cfg(test)]
mod tests;
