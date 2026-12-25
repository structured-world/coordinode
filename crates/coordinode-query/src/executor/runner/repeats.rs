//! The relationships the steps of a pattern pass on to each other, so that
//! none is crossed twice (see [`RepeatGuard`]). They travel in the rows
//! between the steps, under a name no query can use.

use coordinode_core::graph::types::{PathRel, PathValue, Value};

use super::{RowSource, SourcedHop, path_rel};
use crate::executor::row::Row;
use crate::planner::repeats::{PassedOn, RepeatGuard};

/// What the relationships passed on are bound to. No query can bind it: a
/// quoted name holds any character but a backtick.
const PASSED_ON: &str = "``crossed";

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

impl RowSource<'_> {
    /// Bind in `row`, one of a single hop, what the later steps have to skip.
    pub(super) fn pass_on_hop(self, row: &mut Row, crossed: SourcedHop) {
        if self.params.repeat_guard.passes_on.takes(crossed) {
            let own = path_rel(crossed, self.params.edge_types, self.crossed);
            self.pass_on(row, &[own]);
        } else {
            self.pass_on(row, &[]);
        }
    }

    /// Bind in `rows`, those of a path that ends with `last`, its `route`
    /// where the pattern names it, and what the later steps have to skip.
    pub(super) fn bind_route(
        self,
        rows: &mut [Row],
        last: SourcedHop,
        route: impl FnOnce() -> PathValue,
    ) {
        let params = self.params;
        // A path of several hops is passed on whole or not at all.
        let passed = params.repeat_guard.passes_on.takes(last);
        let needed = !rows.is_empty() && (passed || params.path_variable.is_some());
        let route = needed.then(route);
        let own = route.as_ref().filter(|_| passed);
        for row in rows {
            if let (Some(name), Some(path)) = (params.path_variable, &route) {
                row.insert(name.to_string(), Value::Path(path.clone()));
            }
            self.pass_on(row, own.map_or(&[], |path| &path.rels));
        }
    }

    /// Bind in `row` what the later steps have to skip: what the earlier ones
    /// passed on, and `own`, the relationships of this one.
    pub(super) fn pass_on(self, row: &mut Row, own: &[PathRel]) {
        if self.params.repeat_guard.ends || (self.earlier.is_empty() && own.is_empty()) {
            return;
        }
        let path = PathValue {
            nodes: Vec::new(),
            rels: [self.earlier, own].concat(),
        };
        row.insert(PASSED_ON.to_string(), Value::Path(path));
    }
}
