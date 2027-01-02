//! The relationships the steps of a pattern pass on to each other, so that
//! none is crossed twice (see [`RepeatGuard`]). They travel in the rows
//! between the steps, under a name no query can use.

use coordinode_core::budget::MemoryCharge;
use coordinode_core::graph::types::{PathRel, PathValue, Value};

use super::{ExecutionError, RowSource, SourcedHop, list_bytes, path_rel};
use crate::executor::evaluated::allocated;
use crate::executor::row::{Row, keep_column};
use crate::planner::repeats::{PassedOn, RepeatGuard};

/// What the relationships passed on are bound to. No query can bind it: a
/// quoted name holds any character but a backtick. Neither is it a column
/// kept beside a value: such a one ends with the value's name.
const PASSED_ON: &str = "`crossed`";

/// Take out of `row` what the earlier steps passed on, for a step guarded by
/// `guard`. One without a guard leaves it, for a later step.
pub(super) fn take_passed_on(row: &mut Row, guard: RepeatGuard) -> Vec<PathRel> {
    if guard == RepeatGuard::default() {
        return Vec::new();
    }
    match row.remove(PASSED_ON) {
        Some(Value::Path(path)) => path.rels,
        _ => Vec::new(),
    }
}

/// Drop from `rows` what the steps so far passed on: no later step follows.
pub(super) fn drop_passed_on(rows: &mut [Row]) {
    for row in rows {
        row.remove(PASSED_ON);
    }
}

/// Whether one of `earlier` is of the type `hop` crossed from `from`, between
/// the same two nodes the same way round.
pub(super) fn crossed_the_pair(
    earlier: &[PathRel],
    crossed: SourcedHop,
    edge_types: &[String],
) -> bool {
    earlier
        .iter()
        .any(|rel| same_pair(rel, crossed, edge_types))
}

/// Whether one of `earlier` is the relationship `hop` crossed from `from`,
/// told from the others of its pair by `discriminator`.
pub(super) fn crossed_before(
    earlier: &[PathRel],
    crossed: SourcedHop,
    edge_types: &[String],
    discriminator: Option<&Value>,
) -> bool {
    earlier.iter().any(|rel| {
        same_pair(rel, crossed, edge_types) && rel.discriminator.as_ref() == discriminator
    })
}

fn same_pair(rel: &PathRel, (from, hop): SourcedHop, edge_types: &[String]) -> bool {
    hop.endpoints(from) == (rel.source, rel.target)
        && edge_types.get(hop.edge_type) == Some(&rel.edge_type)
}

impl PassedOn {
    /// Whether the relationship `hop` crosses from `from` is passed on.
    pub(super) fn takes(self, (from, hop): SourcedHop) -> bool {
        match self {
            Self::Nothing => false,
            Self::Loops => hop.target == from,
            Self::All => true,
        }
    }
}

/// What the relationships of a list allocate beside it.
fn contents(rels: &[PathRel]) -> u64 {
    rels.iter()
        .map(|rel| rel.edge_type.len() as u64 + rel.discriminator.as_ref().map_or(0, allocated))
        .sum()
}

impl RowSource<'_> {
    /// Bind in `row`, one of a single hop, what the later steps have to skip.
    /// `paid` pays for it before it is made.
    pub(super) fn pass_on_hop(
        self,
        row: &mut Row,
        crossed: SourcedHop,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError> {
        let edge_types = self.params.edge_types;
        let (_, hop) = crossed;
        let own = self.params.repeat_guard.passes_on.takes(crossed).then(|| {
            let held = edge_types.get(hop.edge_type).map_or(0, String::len) as u64
                + hop.discriminator(self.crossed).map_or(0, allocated);
            let made = move || path_rel(crossed, edge_types, self.crossed);
            (held, core::iter::once_with(made))
        });
        self.pass_on(row, own, paid)
    }

    /// Bind in `rows`, those of a path that ends with `last`, its `route`
    /// where the pattern names it, and what the later steps have to skip.
    /// `paid` pays for each copy before it is made; the route pays for itself.
    pub(super) fn bind_route(
        self,
        rows: &mut [Row],
        last: SourcedHop,
        route: impl FnOnce(&mut MemoryCharge<'_>) -> Result<PathValue, ExecutionError>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError> {
        // A path of several hops is passed on whole or not at all.
        let passed = self.params.repeat_guard.passes_on.takes(last);
        let named = self.params.path_variable;
        let mut route = match !rows.is_empty() && (passed || named.is_some()) {
            true => Some(route(paid)?),
            false => None,
        };
        for row in &mut *rows {
            let own = route.as_ref().filter(|_| passed);
            let own = own.map(|path| (contents(&path.rels), path.rels.iter().cloned()));
            self.pass_on(row, own, paid)?;
        }
        let Some(path) = route.take().map(Value::Path) else {
            return Ok(());
        };
        let held = allocated(&path);
        let (Some(name), Some((last, others))) = (named, rows.split_last_mut()) else {
            // Made only to be passed on.
            drop(path);
            paid.shrink(held);
            return Ok(());
        };
        for row in others {
            paid.grow(held)?;
            keep_column(row, name, path.clone(), paid)?;
        }
        keep_column(last, name, path, paid)?;
        Ok(())
    }

    /// Bind in `row` what the later steps have to skip: what the earlier ones
    /// passed on, and `own`, the relationships of this one, after what they
    /// allocate beside their list.
    fn pass_on(
        self,
        row: &mut Row,
        own: Option<(u64, impl ExactSizeIterator<Item = PathRel>)>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError> {
        if self.params.repeat_guard.ends || (self.earlier.is_empty() && own.is_none()) {
            return Ok(());
        }
        let (held, added) = own
            .as_ref()
            .map_or((0, 0), |(held, own)| (*held, own.len()));
        let count = self.earlier.len() + added;
        paid.grow(list_bytes::<PathRel>(count) + contents(self.earlier) + held)?;
        let mut rels = Vec::with_capacity(count);
        rels.extend_from_slice(self.earlier);
        rels.extend(own.into_iter().flat_map(|(_, own)| own));
        let nodes = Vec::new();
        keep_column(row, PASSED_ON, Value::Path(PathValue { nodes, rels }), paid)?;
        Ok(())
    }
}
