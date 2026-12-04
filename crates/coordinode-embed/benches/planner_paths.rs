//! Choosing between two indexed equalities: which access path wins, and what
//! the choice itself costs.
//!
//! For `n.aK = 1 AND n.bK = 1` over one label, every eligible path is run on
//! one pinned snapshot, forced, by this harness:
//! - `idx A + doc B`: the `aK` entries, each candidate's record read and its
//!   `bK` checked (the residual filter);
//! - `idx B + doc A`: the same from `bK`;
//! - `merge A∩B`: both entry lists streamed in node order and intersected,
//!   then the records of the matches read;
//! - `seek A∩B`: the shorter list walked, each node looked up in the other
//!   list by a seek, then the records of the matches read.
//!
//! The intersections run here only: the executor has no intersection
//! operator. Each path runs to its first page (25 records) and to the end.
//! Every full result is checked, outside the timing, against the identities
//! the generator put in both lists.
//!
//! Selection policies choose among the same paths, their own cost counted:
//! - `cheap`: only statistics that cost no pass over fresh data: the label
//!   counter, and the lsm range estimate of each list when the index tree
//!   holds no memtable data (the estimate walks the memtable otherwise, so
//!   the policy treats both lists as unknown and keeps the static rule,
//!   `idx A + doc B`);
//! - `probe`: the same, plus, when the estimates are missing or do not
//!   separate the paths, a probe that reads at most `PROBE` entries of each
//!   list: an exhausted list is known exactly, a list that reaches the cap is
//!   a lower bound, and the overlap density is measured over the node range
//!   both probes cover.
//!
//! - `reuse`: the probe run in node order as the merge itself, stopped when
//!   the page is complete, its read prefixes continued by the chosen path;
//! - `short`: the same with the lists read alternately, one entry each, so
//!   the shorter list ends first and the longer is read no further.
//!
//! A parameterized part runs one text, `n.a = $x AND n.b = $y`, with value
//! pairs whose best path differs, and compares the static rule, the first
//! plan cached for the text, a cache keyed by a selectivity class from the
//! range estimates, exact joint statistics of both fields built by one
//! label pass (the broad cost-based comparison point), and a fresh choice
//! per execution. A drift part moves values between executions and
//! compares those statistics left as built, kept current on every write
//! (upkeep timed), the per-execution probe, and `bounded`, the single rule:
//! only cheap statistics, a probe only where no memtable data and no table
//! tombstones bound its physical work, capped prefixes as lower bounds, and
//! otherwise the merge at once. A concurrent part runs the
//! same choices while a writer commits on another thread: every policy
//! checked against every forced path on the pinned snapshot, regret, probe
//! cost, choice flips and the writer's rate beside the reader. A search part counts the
//! join pairs an exhaustive bushy enumeration costs against greedy ordering
//! for chain, star and clique graphs, and the plan cost greedy gives up.
//!
//! Costs per entry read, record read and seek are calibrated on this run.
//! Cases vary the list lengths at a fixed overlap and the overlap at equal
//! lengths, once with the index in memtables and once flushed. A last case
//! grows a hot range in the memtable and times the lsm estimate, the cheap
//! policy's check and the bounded probe against its size.
//!
//! Run: cargo bench -p coordinode-embed --bench planner_paths
//! (`PLANNER_PATHS=cases|hot|sequence|drift|concurrent|search` runs one part only).

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::{BTreeSet, HashMap};
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::index::encoding::{
    decode_entry, encode_tuple, entries_prefix, entry_value_prefix,
};
use coordinode_core::index::identity::GenerationId;
use coordinode_embed::Database;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use lsm_tree::{AbstractTree, Guard as _};

/// Nodes of the label.
const N: usize = 50_000;
/// Records in a first page.
const PAGE: usize = 25;
/// Entries a probe reads at most from each list.
const PROBE: usize = 256;
/// Timed runs per path.
const RUNS: usize = 11;
/// Marker values: one node carries `aK = MARK + 2K`, `bK = MARK + 2K + 1`,
/// values no other node holds, to find each index's key prefix.
const MARK: i64 = 1_000_000;

/// One pair of lists: `aK` on `la` nodes, `bK` on `lb`, `overlap` in both.
struct Case {
    name: &'static str,
    la: usize,
    lb: usize,
    overlap: usize,
}

const CASES: &[Case] = &[
    Case {
        name: "len 100/100, both 10",
        la: 100,
        lb: 100,
        overlap: 10,
    },
    Case {
        name: "len 100/1000, both 10",
        la: 100,
        lb: 1_000,
        overlap: 10,
    },
    Case {
        name: "len 100/10000, both 10",
        la: 100,
        lb: 10_000,
        overlap: 10,
    },
    Case {
        name: "len 1000/10000, both 10",
        la: 1_000,
        lb: 10_000,
        overlap: 10,
    },
    Case {
        name: "len 10000/10000, both 10",
        la: 10_000,
        lb: 10_000,
        overlap: 10,
    },
    Case {
        name: "len 10000/100, both 10",
        la: 10_000,
        lb: 100,
        overlap: 10,
    },
    Case {
        name: "5000/5000, both 0",
        la: 5_000,
        lb: 5_000,
        overlap: 0,
    },
    Case {
        name: "5000/5000, both 50",
        la: 5_000,
        lb: 5_000,
        overlap: 50,
    },
    Case {
        name: "5000/5000, both 500",
        la: 5_000,
        lb: 5_000,
        overlap: 500,
    },
    Case {
        name: "5000/5000, both 2500",
        la: 5_000,
        lb: 5_000,
        overlap: 2_500,
    },
    Case {
        name: "5000/5000, both 5000",
        la: 5_000,
        lb: 5_000,
        overlap: 5_000,
    },
];

/// The position of node `i` in a fixed permutation of `0..N`, so list
/// members spread over the node range instead of forming runs.
fn pos(i: usize) -> usize {
    (i * 7_919) % N
}

fn in_a(c: &Case, i: usize) -> bool {
    pos(i) < c.la
}

fn in_b(c: &Case, i: usize) -> bool {
    let p = pos(i);
    p + c.overlap >= c.la && p + c.overlap < c.la + c.lb
}

/// Where one index's entries of one value lie: the logical prefix the
/// engine's scans take, the generation that decodes them, and the physical
/// prefix in the index tree that the lsm estimate is asked about.
struct List {
    logical: Vec<u8>,
    generation: GenerationId,
    physical: Vec<u8>,
}

/// Find the lists of value `1` of the index whose marker value is `mark`.
fn locate(engine: &StorageEngine, snap: u64, mark: i64) -> List {
    let tag = entries_prefix(GenerationId::from_raw(0))[0];
    let marker_tail = entry_value_prefix(
        GenerationId::from_raw(0),
        &encode_tuple(&[Value::Int(mark)]).expect("tuple"),
    )[entries_prefix(GenerationId::from_raw(0)).len()..]
        .to_vec();
    let one_tail = entry_value_prefix(
        GenerationId::from_raw(0),
        &encode_tuple(&[Value::Int(1)]).expect("tuple"),
    )[entries_prefix(GenerationId::from_raw(0)).len()..]
        .to_vec();
    let head = entries_prefix(GenerationId::from_raw(0)).len();
    let find = |keys: &mut dyn Iterator<Item = Vec<u8>>| -> Vec<u8> {
        for k in keys {
            if k.len() > head && k[head..].starts_with(&marker_tail) {
                return k[..head].to_vec();
            }
        }
        panic!("the marker's entry");
    };
    let mut logical_keys = engine
        .snapshot_prefix_iter(&snap, Partition::Idx, &[tag])
        .expect("scan")
        .map(|g| g.into_inner().expect("entry").0.to_vec());
    let logical_head = find(&mut logical_keys);
    let generation = GenerationId::from_raw(u64::from_be_bytes(
        logical_head[1..9].try_into().expect("8 bytes"),
    ));
    let tree = engine.tree(Partition::Idx).expect("tree");
    let mut physical_keys = tree
        .prefix([tag], snap, None)
        .map(|g| g.key().expect("key").to_vec());
    let physical_head = find(&mut physical_keys);
    let mut logical = logical_head;
    logical.extend_from_slice(&one_tail);
    let mut physical = physical_head;
    physical.extend_from_slice(&one_tail);
    List {
        logical,
        generation,
        physical,
    }
}

/// `prefix` followed by the highest node id: the inclusive end of a list.
fn list_end(prefix: &[u8]) -> Vec<u8> {
    let mut end = prefix.to_vec();
    end.extend_from_slice(&[0xFF; 9]);
    end
}

/// Work one run of a path did.
#[derive(Default, Clone, Copy)]
struct Work {
    keys: usize,
    seeks: usize,
    docs: usize,
}

/// The reads of one snapshot.
struct Reader<'a> {
    engine: &'a StorageEngine,
    snap: u64,
    shard: u16,
}

impl Reader<'_> {
    fn entries(&self, list: &List) -> impl Iterator<Item = u64> + '_ {
        let generation = list.generation;
        self.engine
            .snapshot_prefix_iter(&self.snap, Partition::Idx, &list.logical)
            .expect("scan")
            .map(move |g| {
                let (key, _) = g.into_inner().expect("entry");
                decode_entry(generation, &key).expect("an entry").0
            })
    }

    /// Whether field `field` of node `id`'s record holds `want`.
    fn doc_holds(&self, id: u64, field: u32, want: i64) -> bool {
        self.record(id).get(field) == Some(&Value::Int(want))
    }

    /// The integer values of two fields of node `id`'s record.
    fn fields(&self, id: u64, fa: u32, fb: u32) -> (Option<i64>, Option<i64>) {
        let record = self.record(id);
        let int = |f| match record.get(f) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        };
        (int(fa), int(fb))
    }

    fn record(&self, id: u64) -> NodeRecord {
        let value = self
            .engine
            .snapshot_get(
                &self.snap,
                Partition::Node,
                &encode_node_key(self.shard, NodeId::from_raw(id)),
            )
            .expect("read")
            .expect("the node");
        // A merged record carries a 0x00 prefix; a written one does not.
        let body = if value.first() == Some(&0) {
            &value[1..]
        } else {
            &value[..]
        };
        NodeRecord::from_msgpack(body).expect("record")
    }

    fn read_docs(&self, ids: &[u64], field: u32, want: i64, work: &mut Work) {
        for &id in ids {
            assert!(
                self.doc_holds(id, field, want),
                "a match holds the other field"
            );
            work.docs += 1;
        }
    }

    /// The entries of `list` after node `after`, read by a range scan that
    /// starts past it: a probe's continuation.
    fn entries_after(&self, list: &List, after: u64) -> impl Iterator<Item = u64> + '_ {
        let generation = list.generation;
        let mut start = list.logical.clone();
        start.extend_from_slice(&(after + 1).to_be_bytes());
        self.engine
            .range_seekable(Partition::Idx, &start, &list_end(&list.logical), self.snap)
            .expect("range")
            .map(move |g| {
                let (key, _) = g.into_inner().expect("entry");
                decode_entry(generation, &key).expect("an entry").0
            })
    }

    /// A list's entries with the probed prefix `probed` taken as read: the
    /// rest is read after its last node, unless the probe reached the end
    /// (`done`).
    fn resumed<'s>(
        &'s self,
        list: &'s List,
        probed: &'s [u64],
        done: bool,
    ) -> Box<dyn Iterator<Item = u64> + 's> {
        match probed.last() {
            Some(&last) if !done => {
                Box::new(probed.iter().copied().chain(self.entries_after(list, last)))
            }
            None if !done => Box::new(self.entries(list)),
            _ => Box::new(probed.iter().copied()),
        }
    }

    /// `driver` entries, each record read and `other_field` checked.
    fn residual(
        &self,
        driver: &List,
        other_field: u32,
        other_value: i64,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        self.residual_over(self.entries(driver), other_field, other_value, limit)
    }

    fn residual_over(
        &self,
        ids: impl Iterator<Item = u64>,
        other_field: u32,
        other_value: i64,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        let mut work = Work::default();
        let mut out = Vec::new();
        for id in ids {
            work.keys += 1;
            work.docs += 1;
            if self.doc_holds(id, other_field, other_value) {
                out.push(id);
                if out.len() == limit {
                    break;
                }
            }
        }
        (out, work)
    }

    /// Both lists streamed in node order and intersected, then the matches'
    /// records read.
    fn merge(&self, a: &List, b: &List, field: u32, want: i64, limit: usize) -> (Vec<u64>, Work) {
        self.merge_over(self.entries(a), self.entries(b), field, want, limit)
    }

    fn merge_over(
        &self,
        mut xs: impl Iterator<Item = u64>,
        mut ys: impl Iterator<Item = u64>,
        field: u32,
        want: i64,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        let mut work = Work::default();
        let mut out = Vec::new();
        let (mut x, mut y) = (xs.next(), ys.next());
        work.keys += usize::from(x.is_some()) + usize::from(y.is_some());
        while let (Some(xv), Some(yv)) = (x, y) {
            if xv < yv {
                x = xs.next();
                work.keys += usize::from(x.is_some());
            } else if yv < xv {
                y = ys.next();
                work.keys += usize::from(y.is_some());
            } else {
                out.push(xv);
                if out.len() == limit {
                    break;
                }
                x = xs.next();
                y = ys.next();
                work.keys += usize::from(x.is_some()) + usize::from(y.is_some());
            }
        }
        self.read_docs(&out, field, want, &mut work);
        (out, work)
    }

    /// `driver` walked, each node looked up in `other` by a seek, then the
    /// matches' records read.
    fn seek(
        &self,
        driver: &List,
        other: &List,
        field: u32,
        want: i64,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        self.seek_over(self.entries(driver), other, field, want, limit)
    }

    fn seek_over(
        &self,
        ids: impl Iterator<Item = u64>,
        other: &List,
        field: u32,
        want: i64,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        let mut work = Work::default();
        let mut out = Vec::new();
        let mut probe = self
            .engine
            .range_seekable(
                Partition::Idx,
                &other.logical,
                &list_end(&other.logical),
                self.snap,
            )
            .expect("seekable");
        let mut target = other.logical.clone();
        let base = target.len();
        for id in ids {
            work.keys += 1;
            target.truncate(base);
            target.extend_from_slice(&id.to_be_bytes());
            probe.seek_to(&target);
            work.seeks += 1;
            if matches!(probe.peek_key(), Some(Ok(k)) if k.as_ref() == target.as_slice()) {
                out.push(id);
                if out.len() == limit {
                    break;
                }
            }
        }
        self.read_docs(&out, field, want, &mut work);
        (out, work)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PathKind {
    ResidualA,
    ResidualB,
    Merge,
    SeekA,
    SeekB,
}

impl PathKind {
    const ALL: [Self; 5] = [
        Self::ResidualA,
        Self::ResidualB,
        Self::Merge,
        Self::SeekA,
        Self::SeekB,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::ResidualA => "idx A + doc B",
            Self::ResidualB => "idx B + doc A",
            Self::Merge => "merge A∩B",
            Self::SeekA => "seek A∩B (walk A)",
            Self::SeekB => "seek A∩B (walk B)",
        }
    }
}

/// The two fields, their values and their two lists of a query.
struct Pair {
    a: List,
    b: List,
    field_a: u32,
    field_b: u32,
    value_a: i64,
    value_b: i64,
}

fn run(reader: &Reader<'_>, pair: &Pair, path: PathKind, limit: usize) -> (Vec<u64>, Work) {
    let (fa, va, fb, vb) = (pair.field_a, pair.value_a, pair.field_b, pair.value_b);
    match path {
        PathKind::ResidualA => reader.residual(&pair.a, fb, vb, limit),
        PathKind::ResidualB => reader.residual(&pair.b, fa, va, limit),
        PathKind::Merge => reader.merge(&pair.a, &pair.b, fa, va, limit),
        PathKind::SeekA => reader.seek(&pair.a, &pair.b, fa, va, limit),
        PathKind::SeekB => reader.seek(&pair.b, &pair.a, fa, va, limit),
    }
}

fn p50(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn time<T>(mut f: impl FnMut() -> T) -> Duration {
    f();
    p50((0..RUNS)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(f());
            t.elapsed()
        })
        .collect())
}

/// Seconds per entry read, record read and seek.
#[derive(Clone, Copy)]
struct Costs {
    key: f64,
    doc: f64,
    seek: f64,
}

/// What a policy knows of one list.
#[derive(Clone, Copy, Debug)]
enum Len {
    Unknown,
    Estimate(f64),
    Exact(f64),
    AtLeast(f64),
}

impl Len {
    fn value(self) -> Option<f64> {
        match self {
            Self::Unknown => None,
            Self::Estimate(v) | Self::Exact(v) | Self::AtLeast(v) => Some(v),
        }
    }
}

/// Predicted seconds of `path` to `limit` results, given the list lengths
/// and the expected matches.
fn predict(costs: Costs, path: PathKind, la: f64, lb: f64, out: f64, limit: f64) -> f64 {
    let out = out.max(0.0);
    let got = out.min(limit);
    // The fraction of a list walked before `got` matches are found.
    let walked = |len: f64| if out <= limit { len } else { len * limit / out };
    match path {
        PathKind::ResidualA => walked(la) * (costs.key + costs.doc),
        PathKind::ResidualB => walked(lb) * (costs.key + costs.doc),
        PathKind::Merge => (walked(la) + walked(lb)) * costs.key + got * costs.doc,
        PathKind::SeekA => walked(la) * (costs.key + costs.seek) + got * costs.doc,
        PathKind::SeekB => walked(lb) * (costs.key + costs.seek) + got * costs.doc,
    }
}

fn cheapest(costs: Costs, la: f64, lb: f64, out: f64, limit: f64) -> (PathKind, f64, f64) {
    let mut ranked: Vec<(PathKind, f64)> = PathKind::ALL
        .iter()
        .map(|&p| (p, predict(costs, p, la, lb, out, limit)))
        .collect();
    ranked.sort_by(|x, y| x.1.total_cmp(&y.1));
    (ranked[0].0, ranked[0].1, ranked[1].1)
}

/// Whether the index tree holds memtable data, from counters only.
fn memtable_empty(engine: &StorageEngine) -> bool {
    let tree = engine.tree(Partition::Idx).expect("tree");
    tree.active_memtable_is_empty() && tree.sealed_memtable_count() == 0
}

fn estimate(engine: &StorageEngine, snap: u64, list: &List) -> f64 {
    let tree = engine.tree(Partition::Idx).expect("tree");
    tree.approximate_range_cardinality(
        (
            Bound::Included(list.physical.clone()),
            Bound::Included(list_end(&list.physical)),
        ),
        snap,
    )
    .expect("estimate")
    .rows as f64
}

/// A policy's choice and what it read to make it.
struct Choice {
    path: PathKind,
    la: Len,
    lb: Len,
    probed: usize,
    /// The probed prefixes of A and B, empty without a probe.
    xs: Vec<u64>,
    ys: Vec<u64>,
    /// Whether the probe read A, B to its end.
    a_done: bool,
    b_done: bool,
}

impl Choice {
    /// A choice made from statistics alone, nothing read.
    fn unprobed(path: PathKind, la: Len, lb: Len) -> Self {
        Self {
            path,
            la,
            lb,
            probed: 0,
            xs: Vec::new(),
            ys: Vec::new(),
            a_done: false,
            b_done: false,
        }
    }
}

/// Only statistics that cost no pass over memtable data.
fn cheap(
    engine: &StorageEngine,
    snap: u64,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
) -> Choice {
    if !memtable_empty(engine) {
        return Choice::unprobed(PathKind::ResidualA, Len::Unknown, Len::Unknown);
    }
    let (la, lb) = (
        estimate(engine, snap, &pair.a),
        estimate(engine, snap, &pair.b),
    );
    let out = la * lb / label_rows;
    let (path, _, _) = cheapest(costs, la, lb, out, limit);
    Choice::unprobed(path, Len::Estimate(la), Len::Estimate(lb))
}

/// The SST estimates of both lists when the index tree holds no memtable
/// data. `Ok` when they settle the choice without a probe: the best two
/// paths 4x apart, or, with `gate`, the best path predicted to cost less
/// than the probe itself.
fn estimated(
    engine: &StorageEngine,
    snap: u64,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
    gate: bool,
) -> Result<Choice, Option<(f64, f64)>> {
    if !memtable_empty(engine) {
        return Err(None);
    }
    let (la, lb) = (
        estimate(engine, snap, &pair.a),
        estimate(engine, snap, &pair.b),
    );
    let (path, best, second) = cheapest(costs, la, lb, la * lb / label_rows, limit);
    let probe_cost = 2.0 * PROBE as f64 * costs.key;
    if second >= 4.0 * best || (gate && best < probe_cost) {
        return Ok(Choice::unprobed(path, Len::Estimate(la), Len::Estimate(lb)));
    }
    Err(Some((la, lb)))
}

/// Choose from probed prefixes of both lists: an exhausted prefix is the
/// list's exact length, any other a lower bound. `known` holds the SST
/// estimates when there are any.
fn from_prefixes(
    xs: Vec<u64>,
    ys: Vec<u64>,
    (a_done, b_done): (bool, bool),
    known: Option<(f64, f64)>,
    label_rows: f64,
    costs: Costs,
    limit: f64,
) -> Choice {
    let probed = xs.len() + ys.len();
    let len_of = |ids: &[u64], done: bool, est: Option<f64>| {
        if done {
            Len::Exact(ids.len() as f64)
        } else {
            Len::AtLeast(est.unwrap_or(0.0).max(ids.len() as f64))
        }
    };
    let la = len_of(&xs, a_done, known.map(|k| k.0));
    let lb = len_of(&ys, b_done, known.map(|k| k.1));
    // Overlap density over the node range both prefixes cover: up to the
    // last read node of a list that was not exhausted, everywhere for one
    // that was.
    let reach = |ids: &[u64], done: bool| {
        if done {
            u64::MAX
        } else {
            ids.last().copied().unwrap_or(0)
        }
    };
    let shared = reach(&xs, a_done).min(reach(&ys, b_done));
    let xs_in: BTreeSet<u64> = xs.iter().copied().filter(|&id| id <= shared).collect();
    let ys_in: Vec<u64> = ys.iter().copied().filter(|&id| id <= shared).collect();
    let both = ys_in.iter().filter(|id| xs_in.contains(id)).count() as f64;
    let smaller_in = xs_in.len().min(ys_in.len()).max(1) as f64;
    // A list known only from below is priced at its upper bound, the label's
    // rows, unless an estimate says more: a lower bound is not a length, and
    // pricing a walk of it at the prefix would favour walking an unbounded
    // list. Without an estimate, the prefix extrapolates: its entries
    // covered the node range up to their last id, so the list holds about
    // that many times the label's span over that coverage. The span is taken
    // as the label's rows, which assumes the label's node ids are dense.
    let first_id = xs.first().copied().min(ys.first().copied()).unwrap_or(0);
    let walk = |len: Len, est: Option<f64>, ids: &[u64]| match len {
        Len::AtLeast(_) => est.unwrap_or_else(|| {
            let last = ids.last().copied().unwrap_or(first_id);
            let covered = (last.saturating_sub(first_id) + 1) as f64;
            (ids.len() as f64 * label_rows / covered).min(label_rows)
        }),
        other => other.value().expect("probed"),
    };
    let (va, vb) = (
        walk(la, known.map(|k| k.0), &xs),
        walk(lb, known.map(|k| k.1), &ys),
    );
    let out = both / smaller_in * va.min(vb);
    let (path, _, _) = cheapest(costs, va, vb, out, limit);
    Choice {
        path,
        la,
        lb,
        probed,
        xs,
        ys,
        a_done,
        b_done,
    }
}

/// The cheap statistics, then a probe of at most `PROBE` entries of each list
/// when they are missing or do not separate the best two paths by 4x. With
/// `gate`, an estimated best path predicted to cost less than the probe
/// itself is taken without probing.
fn probe(
    engine: &StorageEngine,
    reader: &Reader<'_>,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
    gate: bool,
) -> Choice {
    probe_with(engine, reader, pair, label_rows, costs, limit, gate, false)
}

/// [`probe`]; with `estimate_capped`, two prefixes that both reach the cap
/// with no SST estimate in hand are sized by the lsm range estimate, its
/// memtable walk paid, instead of extrapolating from the node range they
/// cover (which assumes the list's members spread evenly over node ids).
#[allow(clippy::too_many_arguments)]
fn probe_with(
    engine: &StorageEngine,
    reader: &Reader<'_>,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
    gate: bool,
    estimate_capped: bool,
) -> Choice {
    let mut known = match estimated(engine, reader.snap, pair, label_rows, costs, limit, gate) {
        Ok(choice) => return choice,
        Err(known) => known,
    };
    let (xs, ys, done) = match read_prefixes(reader, pair, limit) {
        Ok(page) => return page,
        Err(prefixes) => prefixes,
    };
    if estimate_capped && known.is_none() && !done.0 && !done.1 {
        known = Some((
            estimate(engine, reader.snap, &pair.a),
            estimate(engine, reader.snap, &pair.b),
        ));
    }
    from_prefixes(xs, ys, done, known, label_rows, costs, limit)
}

/// The single selection rule. Only statistics known to be cheap: the
/// counter check, and the SST range estimates when the index tree holds no
/// memtable data (no memtable walk is ever paid for a choice). A probe only
/// where its physical work is bounded: no memtable data and no tombstones in
/// the tree's tables, so every entry it visits is live and it visits at most
/// `PROBE + 1` per list (a timer around an uninterruptible `next()` bounds
/// nothing). Two prefixes that both reach the cap are lower bounds and are
/// priced by the estimates, never by the node-id span they cover. Where no
/// such probe is possible and the estimates settle nothing, the merge runs
/// at once: it reads each list at most once in node order and records only
/// for matches, so lengths that are unknown cannot make it read every record
/// of a long list, which a residual plan on the wrong list does.
fn bounded(
    engine: &StorageEngine,
    reader: &Reader<'_>,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
) -> Choice {
    let known = match estimated(engine, reader.snap, pair, label_rows, costs, limit, true) {
        Ok(choice) => return choice,
        Err(known) => known,
    };
    let tree = engine.tree(Partition::Idx).expect("tree");
    // `known` is present only when the tree holds no memtable data.
    if known.is_none() || tree.tombstone_count() > 0 {
        return Choice::unprobed(PathKind::Merge, Len::Unknown, Len::Unknown);
    }
    match read_prefixes(reader, pair, limit) {
        Ok(page) => page,
        Err((xs, ys, done)) => from_prefixes(xs, ys, done, known, label_rows, costs, limit),
    }
}

/// Probed prefixes of both lists and whether each read reached the list's
/// end; or, `Ok`, the merge choice when a page was found within the probe.
type Prefixes = (Vec<u64>, Vec<u64>, (bool, bool));

/// Read both lists in node order, as a merge would, stopping as soon as
/// `limit` nodes are in both: a page found within the probe is the answer,
/// read once. Otherwise each list is read on to `PROBE + 1` entries (or its
/// end).
fn read_prefixes(reader: &Reader<'_>, pair: &Pair, limit: f64) -> Result<Choice, Prefixes> {
    let mut xs: Vec<u64> = Vec::new();
    let mut ys: Vec<u64> = Vec::new();
    let mut ai = reader.entries(&pair.a);
    let mut bi = reader.entries(&pair.b);
    let (mut x, mut y) = (ai.next(), bi.next());
    let mut found = 0usize;
    while let (Some(xv), Some(yv)) = (x, y) {
        if xs.len() > PROBE || ys.len() > PROBE || (found as f64) >= limit {
            break;
        }
        if xv <= yv {
            xs.push(xv);
            x = ai.next();
        }
        if yv <= xv {
            ys.push(yv);
            y = bi.next();
        }
        found += usize::from(xv == yv);
    }
    if (found as f64) >= limit {
        let probed = xs.len() + ys.len();
        return Ok(Choice {
            path: PathKind::Merge,
            la: Len::AtLeast(xs.len() as f64),
            lb: Len::AtLeast(ys.len() as f64),
            probed,
            xs,
            ys,
            a_done: x.is_none(),
            b_done: y.is_none(),
        });
    }
    for (ids, next, rest) in [
        (&mut xs, x, &mut ai as &mut dyn Iterator<Item = u64>),
        (&mut ys, y, &mut bi),
    ] {
        let mut next = next;
        while ids.len() <= PROBE {
            let Some(v) = next else { break };
            ids.push(v);
            next = rest.next();
        }
    }
    // A prefix of at most `PROBE` entries is the whole list: the read stopped
    // at its end, not at the cap.
    let done = (xs.len() <= PROBE, ys.len() <= PROBE);
    Err((xs, ys, done))
}

/// The probe with the lists read alternately, one entry from each, instead
/// of in node order: the shorter list ends first, and the longer one is read
/// no further than the shorter's length. Matches are counted over the node
/// range both prefixes cover, so a page found there is the answer, as in
/// [`probe`]. When the exhausted list ends inside what was read of the
/// other, the intersection is complete and only the matches' records remain.
fn probe_short(
    engine: &StorageEngine,
    reader: &Reader<'_>,
    pair: &Pair,
    label_rows: f64,
    costs: Costs,
    limit: f64,
    gate: bool,
) -> Choice {
    let known = match estimated(engine, reader.snap, pair, label_rows, costs, limit, gate) {
        Ok(choice) => return choice,
        Err(known) => known,
    };
    let mut xs: Vec<u64> = Vec::new();
    let mut ys: Vec<u64> = Vec::new();
    let mut ai = reader.entries(&pair.a);
    let mut bi = reader.entries(&pair.b);
    let (mut a_done, mut b_done) = (false, false);
    // In-memory merge cursor over the read prefixes: an entry is passed only
    // when the other prefix already holds a larger one, which no later entry
    // of that sorted list can match.
    let (mut i, mut j, mut found) = (0usize, 0usize, 0usize);
    while !a_done && !b_done && (xs.len() <= PROBE || ys.len() <= PROBE) {
        match ai.next() {
            Some(v) => xs.push(v),
            None => a_done = true,
        }
        match bi.next() {
            Some(v) => ys.push(v),
            None => b_done = true,
        }
        while i < xs.len() && j < ys.len() {
            if xs[i] < ys[j] {
                i += 1;
            } else if ys[j] < xs[i] {
                j += 1;
            } else {
                found += 1;
                i += 1;
                j += 1;
            }
        }
        if (found as f64) >= limit {
            break;
        }
    }
    let probed = xs.len() + ys.len();
    // The intersection is complete when every entry of an exhausted list has
    // been compared, or when both lists are exhausted.
    let complete = (a_done && i == xs.len()) || (b_done && j == ys.len());
    if (found as f64) >= limit || complete {
        return Choice {
            path: PathKind::Merge,
            la: if a_done {
                Len::Exact(xs.len() as f64)
            } else {
                Len::AtLeast(xs.len() as f64)
            },
            lb: if b_done {
                Len::Exact(ys.len() as f64)
            } else {
                Len::AtLeast(ys.len() as f64)
            },
            probed,
            xs,
            ys,
            // Every match is within the prefixes: the merge needs nothing
            // more from either list.
            a_done: true,
            b_done: true,
        };
    }
    from_prefixes(xs, ys, (a_done, b_done), known, label_rows, costs, limit)
}

/// Run `choice`, its probed prefixes taken as already read.
fn run_reusing(
    reader: &Reader<'_>,
    pair: &Pair,
    choice: &Choice,
    limit: usize,
) -> (Vec<u64>, Work) {
    if choice.probed == 0 {
        return run(reader, pair, choice.path, limit);
    }
    let (fa, va, fb, vb) = (pair.field_a, pair.value_a, pair.field_b, pair.value_b);
    let a = || reader.resumed(&pair.a, &choice.xs, choice.a_done);
    let b = || reader.resumed(&pair.b, &choice.ys, choice.b_done);
    match choice.path {
        PathKind::ResidualA => reader.residual_over(a(), fb, vb, limit),
        PathKind::ResidualB => reader.residual_over(b(), fa, va, limit),
        PathKind::Merge => reader.merge_over(a(), b(), fa, va, limit),
        PathKind::SeekA => reader.seek_over(a(), &pair.b, fa, va, limit),
        PathKind::SeekB => reader.seek_over(b(), &pair.a, fa, va, limit),
    }
}

fn load(db: &mut Database) -> HashMap<i64, u64> {
    for (k, _) in CASES.iter().enumerate() {
        db.execute_cypher(&format!("CREATE INDEX la{k} ON :L(a{k})"))
            .expect("index");
        db.execute_cypher(&format!("CREATE INDEX lb{k} ON :L(b{k})"))
            .expect("index");
    }
    let marker: Vec<String> = (0..CASES.len())
        .flat_map(|k| {
            [
                format!("a{k}: {}", MARK + 2 * k as i64),
                format!("b{k}: {}", MARK + 2 * k as i64 + 1),
            ]
        })
        .collect();
    db.execute_cypher(&format!("CREATE (:L {{i: -1, {}}})", marker.join(", ")))
        .expect("marker");
    for start in (0..N).step_by(500) {
        let nodes: Vec<String> = (start..(start + 500).min(N))
            .map(|i| {
                let mut props = vec![format!("i: {i}")];
                for (k, c) in CASES.iter().enumerate() {
                    if in_a(c, i) {
                        props.push(format!("a{k}: 1"));
                    }
                    if in_b(c, i) {
                        props.push(format!("b{k}: 1"));
                    }
                }
                format!("(:L {{{}}})", props.join(", "))
            })
            .collect();
        db.execute_cypher(&format!("CREATE {}", nodes.join(", ")))
            .expect("load");
    }
    // The node id of each generated number, read once: the oracle is the
    // generator's sets mapped through it.
    db.execute_cypher("MATCH (n:L) RETURN n.i AS i, id(n) AS id")
        .expect("ids")
        .iter()
        .map(|row| match (row.get("i"), row.get("id")) {
            (Some(Value::Int(i)), Some(Value::Int(id))) => (*i, *id as u64),
            other => panic!("i and id expected: {other:?}"),
        })
        .collect()
}

fn shard_of(engine: &StorageEngine, snap: u64) -> u16 {
    let key = engine
        .snapshot_prefix_iter(&snap, Partition::Node, b"node:")
        .expect("scan")
        .next()
        .expect("a node")
        .into_inner()
        .expect("entry")
        .0;
    u16::from_be_bytes([key[5], key[6]])
}

fn state(db: &Database, ids: &HashMap<i64, u64>, label: &str) {
    let engine = db.engine();
    let tree = engine.tree(Partition::Idx).expect("tree");
    println!(
        "== index tree {label}: {} tables, active memtable {} entries, {} sealed memtables",
        tree.table_count(),
        tree.active_memtable().len(),
        tree.sealed_memtable_count(),
    );
    let (snap, _pin) = engine.pin_latest_snapshot();
    let reader = Reader {
        engine,
        snap,
        shard: shard_of(engine, snap),
    };
    // `PLANNER_PATHS_POLICIES=1`: check the forced paths but time only the
    // policies, each as one choose-and-execute call.
    let policies_only = std::env::var_os("PLANNER_PATHS_POLICIES").is_some();
    let interner = db.interner().expect("interner");
    let label_rows = *db.label_counts().expect("counts").get("L").expect("L") as f64;
    let pairs: Vec<Pair> = (0..CASES.len())
        .map(|k| Pair {
            a: locate(engine, snap, MARK + 2 * k as i64),
            b: locate(engine, snap, MARK + 2 * k as i64 + 1),
            field_a: interner.lookup(&format!("a{k}")).expect("field"),
            field_b: interner.lookup(&format!("b{k}")).expect("field"),
            value_a: 1,
            value_b: 1,
        })
        .collect();

    // Calibration on the 5000/5000, 2500 case: an entry from a full scan of
    // A, a record from the residual path over A, a seek from the seek path
    // walking A.
    let costs = calibrate(
        &reader,
        &pairs[9],
        CASES[9].la as f64,
        CASES[9].overlap as f64,
    );
    println!(
        "   calibrated: entry {:.0} ns, record {:.0} ns, seek {:.0} ns",
        costs.key * 1e9,
        costs.doc * 1e9,
        costs.seek * 1e9
    );

    for (k, (case, pair)) in CASES.iter().zip(&pairs).enumerate() {
        let oracle: Vec<u64> = {
            let mut v: Vec<u64> = (0..N)
                .filter(|&i| in_a(case, i) && in_b(case, i))
                .map(|i| ids[&(i as i64)])
                .collect();
            v.sort_unstable();
            v
        };
        assert_eq!(oracle.len(), case.overlap, "{}", case.name);
        println!("-- {} (k={k})", case.name);
        for (limit, page_name) in [(PAGE, "first page"), (usize::MAX, "full")] {
            let mut measured: Vec<(PathKind, Duration)> = Vec::new();
            for path in PathKind::ALL {
                let (got, work) = run(&reader, pair, path, limit);
                if limit == usize::MAX {
                    assert_eq!(
                        got,
                        oracle,
                        "{} {} binds other nodes",
                        case.name,
                        path.name()
                    );
                } else {
                    assert_eq!(
                        got.as_slice(),
                        &oracle[..PAGE.min(oracle.len())],
                        "{} {} first page",
                        case.name,
                        path.name()
                    );
                }
                if policies_only {
                    continue;
                }
                let took = time(|| run(&reader, pair, path, limit));
                measured.push((path, took));
                println!(
                    "   {page_name:<10} {:<18} {:>10.1?}  entries {:>6} seeks {:>6} records {:>6}",
                    path.name(),
                    took,
                    work.keys,
                    work.seeks,
                    work.docs
                );
            }
            let lim = limit as f64;
            if policies_only {
                // Each policy timed whole, choice and execution under one
                // timer, in nanoseconds; the forced paths were only checked.
                let whole_cheap = time(|| {
                    let c = cheap(engine, snap, pair, label_rows, costs, lim);
                    run(&reader, pair, c.path, limit).0.len()
                });
                let whole_probe = time(|| {
                    let c = probe(engine, &reader, pair, label_rows, costs, lim, false);
                    run(&reader, pair, c.path, limit).0.len()
                });
                let whole_reuse = time(|| {
                    let c = probe(engine, &reader, pair, label_rows, costs, lim, true);
                    run_reusing(&reader, pair, &c, limit).0.len()
                });
                let whole_short = time(|| {
                    let c = probe_short(engine, &reader, pair, label_rows, costs, lim, true);
                    run_reusing(&reader, pair, &c, limit).0.len()
                });
                println!(
                    "   whole {page_name:<10} short {} ns -> {}",
                    whole_short.as_nanos(),
                    probe_short(engine, &reader, pair, label_rows, costs, lim, true)
                        .path
                        .name(),
                );
                println!(
                    "   whole {page_name:<10} cheap {} ns -> {} | probe {} ns -> {} | reuse {} ns -> {}",
                    whole_cheap.as_nanos(),
                    cheap(engine, snap, pair, label_rows, costs, lim)
                        .path
                        .name(),
                    whole_probe.as_nanos(),
                    probe(engine, &reader, pair, label_rows, costs, lim, false)
                        .path
                        .name(),
                    whole_reuse.as_nanos(),
                    probe(engine, &reader, pair, label_rows, costs, lim, true)
                        .path
                        .name(),
                );
                continue;
            }
            let best = measured.iter().map(|m| m.1).min().expect("paths");
            let exec_of = |p: PathKind| measured.iter().find(|m| m.0 == p).expect("measured").1;
            let cheap_choice = cheap(engine, snap, pair, label_rows, costs, lim);
            let cheap_select = time(|| cheap(engine, snap, pair, label_rows, costs, lim).path);
            let probe_choice = probe(engine, &reader, pair, label_rows, costs, lim, false);
            let probe_select =
                time(|| probe(engine, &reader, pair, label_rows, costs, lim, false).path);
            // Gated probe whose read prefix the execution continues from:
            // timed whole, selection and execution together.
            let reuse_choice = probe(engine, &reader, pair, label_rows, costs, lim, true);
            let (reused, reuse_work) = run_reusing(&reader, pair, &reuse_choice, limit);
            let expected = if limit == usize::MAX {
                &oracle[..]
            } else {
                &oracle[..PAGE.min(oracle.len())]
            };
            assert_eq!(
                reused.as_slice(),
                expected,
                "{} reuse binds other nodes",
                case.name
            );
            let reuse_total = time(|| {
                let choice = probe(engine, &reader, pair, label_rows, costs, lim, true);
                run_reusing(&reader, pair, &choice, limit).0.len()
            });
            // The alternating probe, gated and continued the same way.
            let short_choice = probe_short(engine, &reader, pair, label_rows, costs, lim, true);
            let (shorted, short_work) = run_reusing(&reader, pair, &short_choice, limit);
            assert_eq!(
                shorted.as_slice(),
                expected,
                "{} short binds other nodes",
                case.name
            );
            let short_total = time(|| {
                let choice = probe_short(engine, &reader, pair, label_rows, costs, lim, true);
                run_reusing(&reader, pair, &choice, limit).0.len()
            });
            println!(
                "   {page_name:<10} policy short -> {:<18} select+run {:>9.1?}  regret {:>6.2}  (A {:?}, B {:?}, probed {}, then entries {} seeks {} records {})",
                short_choice.path.name(),
                short_total,
                short_total.as_secs_f64() / best.as_secs_f64(),
                short_choice.la,
                short_choice.lb,
                short_choice.probed,
                short_work.keys,
                short_work.seeks,
                short_work.docs,
            );
            println!(
                "   {page_name:<10} policy reuse -> {:<18} select+run {:>9.1?}  regret {:>6.2}  (probed {}, then entries {} seeks {} records {})",
                reuse_choice.path.name(),
                reuse_total,
                reuse_total.as_secs_f64() / best.as_secs_f64(),
                reuse_choice.probed,
                reuse_work.keys,
                reuse_work.seeks,
                reuse_work.docs,
            );
            for (name, choice, select) in [
                ("cheap", cheap_choice, cheap_select),
                ("probe", probe_choice, probe_select),
            ] {
                let total = select + exec_of(choice.path);
                println!(
                    "   {page_name:<10} policy {name:<5} -> {:<18} select {:>8.1?} + run {:>9.1?} = {:>9.1?}  regret {:>6.2}  (A {:?}, B {:?}, probed {})",
                    choice.path.name(),
                    select,
                    exec_of(choice.path),
                    total,
                    total.as_secs_f64() / best.as_secs_f64(),
                    choice.la,
                    choice.lb,
                    choice.probed,
                );
            }
        }
    }
}

/// Costs per entry, record and seek from one pair whose A holds `la` entries
/// and `out` matches: a full scan of A, the residual path over A, the seek
/// path walking A.
fn calibrate(reader: &Reader<'_>, cal: &Pair, la: f64, out: f64) -> Costs {
    let scan = time(|| reader.entries(&cal.a).count()).as_secs_f64();
    let residual = time(|| run(reader, cal, PathKind::ResidualA, usize::MAX)).as_secs_f64();
    let seek = time(|| run(reader, cal, PathKind::SeekA, usize::MAX)).as_secs_f64();
    let doc = (residual - scan) / la;
    Costs {
        key: scan / la,
        doc,
        seek: ((seek - scan - out * doc) / la).max(0.0),
    }
}

/// Nodes of the parameterized fixture.
const S_NODES: usize = 50_000;
/// Marker values of its two indexes.
const S_MARK: i64 = 2_000_000;

/// The value of `a` and `b` on node `i` of the parameterized fixture: 1 on
/// 100 nodes, 2 on 10 000, 3 on the rest, each field over its own
/// permutation, so pairs of values overlap by chance (about la·lb/N).
fn s_values(i: usize) -> (i64, i64) {
    let class = |p: usize| match p {
        0..100 => 1,
        100..10_100 => 2,
        _ => 3,
    };
    (class((i * 7_919) % S_NODES), class((i * 104_729) % S_NODES))
}

/// One parameterized text, `MATCH (n:S) WHERE n.a = $x AND n.b = $y`,
/// executed with value pairs whose best access differs. Compared over the
/// whole sequence, choice and execution timed together: the static rule
/// (text order, index on `a`), the plan of the first execution cached for
/// the text, a cache keyed by a selectivity class derived from each list's
/// range estimate (log4 buckets; the estimates are paid on every execution),
/// and a fresh choice per execution (the reuse policy).
fn sequence() {
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let ids = load_s(&mut db);
    let values: &[(i64, i64)] = &[(1, 2), (2, 1), (2, 2), (3, 3), (1, 3), (3, 1), (2, 3)];
    sequence_state(&db, &ids, values, "as loaded");
    db.engine()
        .persist_partition(Partition::Idx)
        .expect("flush");
    db.engine()
        .persist_partition(Partition::Node)
        .expect("flush");
    sequence_state(&db, &ids, values, "flushed");
}

/// Load the parameterized fixture; node ids by the generator's number `i`.
fn load_s(db: &mut Database) -> HashMap<i64, u64> {
    db.execute_cypher("CREATE INDEX sa ON :S(a)")
        .expect("index");
    db.execute_cypher("CREATE INDEX sb ON :S(b)")
        .expect("index");
    db.execute_cypher(&format!(
        "CREATE (:S {{i: -1, a: {S_MARK}, b: {}}})",
        S_MARK + 1
    ))
    .expect("marker");
    for start in (0..S_NODES).step_by(1_000) {
        let nodes: Vec<String> = (start..(start + 1_000).min(S_NODES))
            .map(|i| {
                let (a, b) = s_values(i);
                format!("(:S {{i: {i}, a: {a}, b: {b}}})")
            })
            .collect();
        db.execute_cypher(&format!("CREATE {}", nodes.join(", ")))
            .expect("load");
    }
    db.execute_cypher("MATCH (n:S) RETURN n.i AS i, id(n) AS id")
        .expect("ids")
        .iter()
        .map(|row| match (row.get("i"), row.get("id")) {
            (Some(Value::Int(i)), Some(Value::Int(id))) => (*i, *id as u64),
            other => panic!("i and id expected: {other:?}"),
        })
        .collect()
}

/// Exact per-value and joint counts of `a` and `b`: the column-group
/// statistics a broad cost-based planner keeps.
#[derive(Default, Clone)]
struct Joint {
    a: HashMap<i64, u64>,
    b: HashMap<i64, u64>,
    ab: HashMap<(i64, i64), u64>,
}

impl Joint {
    /// Count one record holding `(a, b)` in (`delta` 1) or out (-1).
    fn add(&mut self, a: i64, b: i64, delta: i64) {
        fn bump<K: std::hash::Hash + Eq>(map: &mut HashMap<K, u64>, key: K, delta: i64) {
            let count = map.entry(key).or_insert(0);
            *count = count
                .checked_add_signed(delta)
                .expect("count stays non-negative");
        }
        bump(&mut self.a, a, delta);
        bump(&mut self.b, b, delta);
        bump(&mut self.ab, (a, b), delta);
    }

    /// One full pass over the label's records.
    fn build(reader: &Reader<'_>, ids: &HashMap<i64, u64>, fa: u32, fb: u32) -> Self {
        let mut joint = Self::default();
        for &id in ids.values() {
            if let (Some(a), Some(b)) = reader.fields(id, fa, fb) {
                joint.add(a, b, 1);
            }
        }
        joint
    }

    /// List lengths and matches for `a = x AND b = y`.
    fn lens(&self, x: i64, y: i64) -> (f64, f64, f64) {
        (
            self.a.get(&x).copied().unwrap_or(0) as f64,
            self.b.get(&y).copied().unwrap_or(0) as f64,
            self.ab.get(&(x, y)).copied().unwrap_or(0) as f64,
        )
    }

    fn counts(&self) -> usize {
        self.a.len() + self.b.len() + self.ab.len()
    }
}

fn sequence_state(db: &Database, ids: &HashMap<i64, u64>, values: &[(i64, i64)], label: &str) {
    let engine = db.engine();
    let (snap, _pin) = engine.pin_latest_snapshot();
    let reader = Reader {
        engine,
        snap,
        shard: shard_of(engine, snap),
    };
    let interner = db.interner().expect("interner");
    let (field_a, field_b) = (
        interner.lookup("a").expect("field"),
        interner.lookup("b").expect("field"),
    );
    let label_rows = *db.label_counts().expect("counts").get("S").expect("S") as f64;
    let pairs: Vec<Pair> = values
        .iter()
        .map(|&(x, y)| Pair {
            a: locate_value(engine, snap, S_MARK, x),
            b: locate_value(engine, snap, S_MARK + 1, y),
            field_a,
            field_b,
            value_a: x,
            value_b: y,
        })
        .collect();
    let oracles: Vec<Vec<u64>> = values
        .iter()
        .map(|&v| {
            let mut o: Vec<u64> = (0..S_NODES)
                .filter(|&i| s_values(i) == v)
                .map(|i| ids[&(i as i64)])
                .collect();
            o.sort_unstable();
            o
        })
        .collect();
    // Calibrated on (2, 2): 10 000 entries in A.
    let cal = values.iter().position(|&v| v == (2, 2)).expect("(2, 2)");
    let costs = calibrate(&reader, &pairs[cal], 10_000.0, oracles[cal].len() as f64);
    println!(
        "== parameterized text, {label}: entry {:.0} ns, record {:.0} ns, seek {:.0} ns",
        costs.key * 1e9,
        costs.doc * 1e9,
        costs.seek * 1e9
    );
    let class_of = |pair: &Pair| {
        let bucket = |v: f64| (v.max(1.0).log(4.0)) as u8;
        (
            bucket(estimate(engine, snap, &pair.a)),
            bucket(estimate(engine, snap, &pair.b)),
        )
    };
    // The broad-CBO comparison point: exact column-group statistics, built
    // by one pass over the label before the sequence (maintenance, not
    // per-statement work), then read by the `joint` policy at no cost.
    let started = Instant::now();
    let joint = Joint::build(&reader, ids, field_a, field_b);
    println!(
        "   joint statistics: one label pass {:.1?}, {} counts",
        started.elapsed(),
        joint.counts()
    );
    for (limit, page_name) in [(PAGE, "first page"), (usize::MAX, "full")] {
        let lim = limit as f64;
        let expected = |k: usize| {
            if limit == usize::MAX {
                &oracles[k][..]
            } else {
                &oracles[k][..PAGE.min(oracles[k].len())]
            }
        };
        // Best forced path per value pair: the regret base.
        let mut best_total = Duration::ZERO;
        for (k, pair) in pairs.iter().enumerate() {
            let mut best = Duration::MAX;
            let mut best_path = PathKind::ResidualA;
            for path in PathKind::ALL {
                assert_eq!(
                    run(&reader, pair, path, limit).0.as_slice(),
                    expected(k),
                    "{:?} {}",
                    values[k],
                    path.name()
                );
                let took = time(|| run(&reader, pair, path, limit));
                if took < best {
                    best = took;
                    best_path = path;
                }
            }
            println!(
                "   {page_name:<10} {:?}: {} matches, best {} {:.1?}",
                values[k],
                oracles[k].len(),
                best_path.name(),
                best
            );
            best_total += best;
        }
        // Each policy timed per value pair, choice and execution together,
        // with its cache warmed by one pass over the whole sequence first.
        let mut first: Option<PathKind> = None;
        let mut classes: HashMap<(u8, u8), PathKind> = HashMap::new();
        let mut policy = |name: &str, k: usize| -> (Vec<u64>, PathKind) {
            let pair = &pairs[k];
            match name {
                "static" => (
                    run(&reader, pair, PathKind::ResidualA, limit).0,
                    PathKind::ResidualA,
                ),
                "first" => {
                    let path = *first.get_or_insert_with(|| {
                        probe(engine, &reader, pair, label_rows, costs, lim, true).path
                    });
                    (run(&reader, pair, path, limit).0, path)
                }
                "class" => {
                    let class = class_of(pair);
                    let path = *classes.entry(class).or_insert_with(|| {
                        probe(engine, &reader, pair, label_rows, costs, lim, true).path
                    });
                    (run(&reader, pair, path, limit).0, path)
                }
                "joint" => {
                    let (la, lb, out) = joint.lens(pair.value_a, pair.value_b);
                    let path = cheapest(costs, la, lb, out, lim).0;
                    (run(&reader, pair, path, limit).0, path)
                }
                name => {
                    let choice = probe_with(
                        engine,
                        &reader,
                        pair,
                        label_rows,
                        costs,
                        lim,
                        true,
                        name == "each+est",
                    );
                    (run_reusing(&reader, pair, &choice, limit).0, choice.path)
                }
            }
        };
        for name in ["static", "first", "class", "joint", "each", "each+est"] {
            for (k, v) in values.iter().enumerate() {
                let (got, _) = policy(name, k);
                assert_eq!(got.as_slice(), expected(k), "{name} {v:?}");
            }
            let mut total = Duration::ZERO;
            let mut chosen = Vec::new();
            for k in 0..pairs.len() {
                total += time(|| policy(name, k).0.len());
                chosen.push(policy(name, k).1.name());
            }
            println!(
                "   {page_name:<10} policy {name:<8} sequence {:>9.1?}  regret {:>6.2}  paths {chosen:?}",
                total,
                total.as_secs_f64() / best_total.as_secs_f64(),
            );
        }
    }
}

/// Writes between executions shift the distribution: nodes with `a = 3` are
/// moved to `a = 1` in rounds, and the same value pairs run after each
/// round. Compared: the joint statistics as built before the writes
/// (`stale`), the same kept current on every write with that upkeep timed
/// (`kept`), the per-execution probe (`each`) and the same sizing two
/// capped prefixes by the range estimate (`each+est`), against the best
/// forced path of each round.
fn drift() {
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let ids = load_s(&mut db);
    db.engine()
        .persist_partition(Partition::Idx)
        .expect("flush");
    db.engine()
        .persist_partition(Partition::Node)
        .expect("flush");
    let mut values: Vec<(i64, i64)> = (0..S_NODES).map(s_values).collect();
    let interner = db.interner().expect("interner");
    let (field_a, field_b) = (
        interner.lookup("a").expect("field"),
        interner.lookup("b").expect("field"),
    );
    let pair_of = |engine: &StorageEngine, snap: u64, (x, y): (i64, i64)| Pair {
        a: locate_value(engine, snap, S_MARK, x),
        b: locate_value(engine, snap, S_MARK + 1, y),
        field_a,
        field_b,
        value_a: x,
        value_b: y,
    };
    let (stale, costs) = {
        let engine = db.engine();
        let (snap, _pin) = engine.pin_latest_snapshot();
        let reader = Reader {
            engine,
            snap,
            shard: shard_of(engine, snap),
        };
        let cal = pair_of(engine, snap, (2, 2));
        let out = values.iter().filter(|&&v| v == (2, 2)).count() as f64;
        (
            Joint::build(&reader, &ids, field_a, field_b),
            calibrate(&reader, &cal, 10_000.0, out),
        )
    };
    let mut kept = stale.clone();
    let movers: Vec<usize> = (0..S_NODES).filter(|&i| values[i].0 == 3).collect();
    let probes = C_PROBES;
    println!("== drift: a = 3 -> a = 1 between executions, statistics built when flushed");
    let mut moved = 0usize;
    for target in [0usize, 2_000, 10_000, 30_000] {
        let mut upkeep = Duration::ZERO;
        if target > moved {
            for chunk in movers[moved..target].chunks(1_000) {
                let list: Vec<String> = chunk.iter().map(ToString::to_string).collect();
                db.execute_cypher(&format!(
                    "MATCH (n:S) WHERE n.i IN [{}] SET n.a = 1",
                    list.join(", ")
                ))
                .expect("move");
            }
            let started = Instant::now();
            for &i in &movers[moved..target] {
                let (a, b) = values[i];
                kept.add(a, b, -1);
                kept.add(1, b, 1);
                values[i].0 = 1;
            }
            upkeep = started.elapsed() / (target - moved) as u32;
            moved = target;
        }
        let engine = db.engine();
        let (snap, _pin) = engine.pin_latest_snapshot();
        let reader = Reader {
            engine,
            snap,
            shard: shard_of(engine, snap),
        };
        let label_rows = *db.label_counts().expect("counts").get("S").expect("S") as f64;
        println!(
            "   moved {moved:>6}  upkeep of kept statistics {upkeep:.1?} per write  memtable {}",
            !memtable_empty(engine)
        );
        let pairs: Vec<Pair> = probes.iter().map(|&v| pair_of(engine, snap, v)).collect();
        let oracles: Vec<Vec<u64>> = probes
            .iter()
            .map(|&v| {
                let mut o: Vec<u64> = (0..S_NODES)
                    .filter(|&i| values[i] == v)
                    .map(|i| ids[&(i as i64)])
                    .collect();
                o.sort_unstable();
                o
            })
            .collect();
        for (limit, page_name) in [(PAGE, "first page"), (usize::MAX, "full")] {
            let lim = limit as f64;
            let mut totals = [Duration::ZERO; 6];
            for (k, pair) in pairs.iter().enumerate() {
                let expected = if limit == usize::MAX {
                    &oracles[k][..]
                } else {
                    &oracles[k][..PAGE.min(oracles[k].len())]
                };
                let mut best = Duration::MAX;
                for path in PathKind::ALL {
                    assert_eq!(run(&reader, pair, path, limit).0.as_slice(), expected);
                    best = best.min(time(|| run(&reader, pair, path, limit)));
                }
                // Statistics read and the cheapest path priced inside the
                // timed call, as every other policy's choice is.
                let by_stats = |joint: &Joint| {
                    let (la, lb, out) = joint.lens(pair.value_a, pair.value_b);
                    cheapest(costs, la, lb, out, lim).0
                };
                let stats_run = |joint: &Joint| run(&reader, pair, by_stats(joint), limit).0;
                let (p_stale, p_kept) = (by_stats(&stale), by_stats(&kept));
                let choose = |est: bool| {
                    probe_with(engine, &reader, pair, label_rows, costs, lim, true, est)
                };
                let pick = || bounded(engine, &reader, pair, label_rows, costs, lim);
                let each = |est: bool| run_reusing(&reader, pair, &choose(est), limit).0;
                let rule = || run_reusing(&reader, pair, &pick(), limit).0;
                assert_eq!(each(false).as_slice(), expected, "each {:?}", probes[k]);
                assert_eq!(each(true).as_slice(), expected, "each+est {:?}", probes[k]);
                assert_eq!(rule().as_slice(), expected, "bounded {:?}", probes[k]);
                let (seen, seen_est, seen_rule) = (choose(false), choose(true), pick());
                let took = [
                    best,
                    time(|| stats_run(&stale)),
                    time(|| stats_run(&kept)),
                    time(|| each(false)),
                    time(|| each(true)),
                    time(rule),
                ];
                for (total, t) in totals.iter_mut().zip(took) {
                    *total += t;
                }
                println!(
                    "     {page_name:<10} {:?}: {} matches  best {:.1?}  stale {} {:.1?}  kept {} {:.1?}  each {} {:.1?} ({:?}/{:?}, {} probed)  each+est {} {:.1?}  bounded {} {:.1?} ({} probed)",
                    probes[k],
                    oracles[k].len(),
                    took[0],
                    p_stale.name(),
                    took[1],
                    p_kept.name(),
                    took[2],
                    seen.path.name(),
                    took[3],
                    seen.la,
                    seen.lb,
                    seen.probed,
                    seen_est.path.name(),
                    took[4],
                    seen_rule.path.name(),
                    took[5],
                    seen_rule.probed,
                );
            }
            let regret = |t: Duration| t.as_secs_f64() / totals[0].as_secs_f64();
            println!(
                "     {page_name:<10} regret  stale {:.2}  kept {:.2}  each {:.2}  each+est {:.2}  bounded {:.2}",
                regret(totals[1]),
                regret(totals[2]),
                regret(totals[3]),
                regret(totals[4]),
                regret(totals[5]),
            );
        }
    }
}

/// Value pairs the drift and concurrent parts choose for.
const C_PROBES: [(i64, i64); 4] = [(1, 2), (1, 3), (2, 1), (3, 1)];
/// Nodes per commit of the concurrent writer.
const C_CHUNK: usize = 500;
/// Measured rounds per phase of the concurrent part.
const C_ROUNDS: usize = 4;
/// Nodes the concurrent writer moves at most per round.
const C_ROUND_WRITES: usize = 6_000;
/// Pause after each commit of the writer that runs beside the reader: a
/// round (about 8 s) then sees a commit about every second.
const C_PACE: Duration = Duration::from_millis(800);

/// Per page: the summed times of the best forced path, the stale and the
/// kept statistics, `each`, `each+est` and `bounded`, each with its choice;
/// the probe alone; queries.
#[derive(Default)]
struct Tally {
    totals: [Duration; 6],
    probe: Duration,
    runs: usize,
}

/// What a round of the concurrent part reads with.
struct Ctx<'a> {
    engine: &'a StorageEngine,
    field_a: u32,
    field_b: u32,
    label_rows: f64,
    costs: Costs,
    stale: &'a Joint,
    kept: &'a parking_lot::Mutex<Joint>,
}

/// One round: a snapshot pinned, every pair of [`C_PROBES`] run by every
/// forced path and chosen by every policy on it. All of them must return the
/// same nodes on that snapshot, whatever the writer commits meanwhile. The
/// full-drain `each+est` choice of each pair goes to `paths`.
fn c_round(ctx: &Ctx<'_>, tallies: &mut [Tally; 2], paths: &mut Vec<PathKind>) {
    let engine = ctx.engine;
    let (snap, _pin) = engine.pin_latest_snapshot();
    let reader = Reader {
        engine,
        snap,
        shard: shard_of(engine, snap),
    };
    for (slot, limit) in [PAGE, usize::MAX].into_iter().enumerate() {
        let lim = limit as f64;
        let tally = &mut tallies[slot];
        for &(x, y) in &C_PROBES {
            let pair = Pair {
                a: locate_value(engine, snap, S_MARK, x),
                b: locate_value(engine, snap, S_MARK + 1, y),
                field_a: ctx.field_a,
                field_b: ctx.field_b,
                value_a: x,
                value_b: y,
            };
            let expected = run(&reader, &pair, PathKind::ALL[0], limit).0;
            let mut best = Duration::MAX;
            for path in PathKind::ALL {
                assert_eq!(
                    run(&reader, &pair, path, limit).0,
                    expected,
                    "{} on {:?}",
                    path.name(),
                    (x, y)
                );
                best = best.min(time(|| run(&reader, &pair, path, limit)));
            }
            let by_stats = |joint: &Joint| {
                let (la, lb, out) = joint.lens(x, y);
                cheapest(ctx.costs, la, lb, out, lim).0
            };
            // The kept statistics are read under their lock, released before
            // the plan runs; the read, the lock and the pricing are inside
            // the timed call, as every other policy's choice is.
            let stale_run = || run(&reader, &pair, by_stats(ctx.stale), limit).0;
            let kept_run = || {
                let path = by_stats(&ctx.kept.lock());
                run(&reader, &pair, path, limit).0
            };
            let choose = |est: bool| {
                probe_with(
                    engine,
                    &reader,
                    &pair,
                    ctx.label_rows,
                    ctx.costs,
                    lim,
                    true,
                    est,
                )
            };
            let pick = || bounded(engine, &reader, &pair, ctx.label_rows, ctx.costs, lim);
            let each = |est: bool| run_reusing(&reader, &pair, &choose(est), limit).0;
            let rule = || run_reusing(&reader, &pair, &pick(), limit).0;
            assert_eq!(stale_run(), expected, "stale {:?}", (x, y));
            assert_eq!(kept_run(), expected, "kept {:?}", (x, y));
            assert_eq!(each(false), expected, "each {:?}", (x, y));
            assert_eq!(each(true), expected, "each+est {:?}", (x, y));
            assert_eq!(rule(), expected, "bounded {:?}", (x, y));
            if limit == usize::MAX {
                paths.push(choose(true).path);
            }
            let took = [
                best,
                time(stale_run),
                time(kept_run),
                time(|| each(false)),
                time(|| each(true)),
                time(rule),
            ];
            for (total, t) in tally.totals.iter_mut().zip(took) {
                *total += t;
            }
            tally.probe += time(|| choose(true));
            tally.runs += 1;
        }
    }
}

/// Run [`C_ROUNDS`] rounds through `round` and print the phase: regret per
/// page, the probe's own cost, and how often the full-drain choice of a pair
/// changed between consecutive rounds.
fn c_phase(ctx: &Ctx<'_>, name: &str, mut round: impl FnMut(&mut [Tally; 2], &mut Vec<PathKind>)) {
    let mut tallies = [Tally::default(), Tally::default()];
    let mut paths = Vec::new();
    let started = Instant::now();
    for _ in 0..C_ROUNDS {
        round(&mut tallies, &mut paths);
    }
    println!(
        "   {name:<20} {C_ROUNDS} rounds in {:.1?}",
        started.elapsed()
    );
    for (tally, page) in tallies.iter().zip(["first page", "full"]) {
        let base = tally.totals[0].as_secs_f64();
        let regret = |i: usize| tally.totals[i].as_secs_f64() / base;
        let per = |d: Duration| d / tally.runs as u32;
        println!(
            "   {name:<20} {page:<10} best {:.1?}/query  regret stale {:.2}  kept {:.2}  each {:.2}  each+est {:.2}  bounded {:.2}  probe {:.1?}/query",
            per(tally.totals[0]),
            regret(1),
            regret(2),
            regret(3),
            regret(4),
            regret(5),
            per(tally.probe),
        );
    }
    let n = C_PROBES.len();
    let changes = (n..paths.len())
        .filter(|&k| paths[k] != paths[k - n])
        .count();
    println!(
        "   {name:<20} full-drain each+est choice changed {changes} times over {} round transitions of {n} pairs  memtable {}",
        C_ROUNDS - 1,
        !memtable_empty(ctx.engine)
    );
}

/// Move `movers` between `a = 3` and `a = 1`, [`C_CHUNK`] nodes per commit,
/// back and forth until `stop` or `budget` nodes moved; the kept statistics
/// follow each commit under their lock, `pace` passes after each. Returns the
/// nodes moved, the time spent in the commits and the upkeep time.
fn write_until(
    db: &mut Database,
    movers: &[usize],
    to_one: &mut bool,
    kept: &parking_lot::Mutex<Joint>,
    stop: &AtomicBool,
    budget: usize,
    pace: Duration,
) -> (usize, Duration, Duration) {
    let (mut moved, mut committing, mut upkeep) = (0usize, Duration::ZERO, Duration::ZERO);
    'writing: loop {
        let (from, to) = if *to_one { (3, 1) } else { (1, 3) };
        for chunk in movers.chunks(C_CHUNK) {
            if stop.load(Ordering::Relaxed) || moved >= budget {
                break 'writing;
            }
            let list: Vec<String> = chunk.iter().map(ToString::to_string).collect();
            let t = Instant::now();
            db.execute_cypher(&format!(
                "MATCH (n:S) WHERE n.i IN [{}] SET n.a = {to}",
                list.join(", ")
            ))
            .expect("move");
            committing += t.elapsed();
            let t = Instant::now();
            {
                let mut joint = kept.lock();
                for &i in chunk {
                    let b = s_values(i).1;
                    joint.add(from, b, -1);
                    joint.add(to, b, 1);
                }
            }
            upkeep += t.elapsed();
            moved += chunk.len();
            std::thread::sleep(pace);
        }
        // A pass that completed leaves every mover on `to`; a stopped one
        // leaves part of them on `from`, which the next pass skips over
        // harmlessly (its SET writes the value the node already holds).
        *to_one = !*to_one;
    }
    (moved, committing, upkeep)
}

/// A writer commits while plans are chosen and run. Choice and execution
/// share one pinned snapshot, so every policy must still return what every
/// forced path returns on it; the part measures what the writer costs them:
/// regret against the best forced path on the same snapshot, the probe's
/// own time, how often a pair's choice flips between rounds, the writer's
/// rate alone and beside the reader, and the upkeep of statistics kept
/// current under a lock the reader also takes. Phases: quiet on flushed
/// data, quiet after the writes (the memtable holds them), writer running.
fn concurrent() {
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let ids = load_s(&mut db);
    db.engine()
        .persist_partition(Partition::Idx)
        .expect("flush");
    db.engine()
        .persist_partition(Partition::Node)
        .expect("flush");
    let interner = db.interner().expect("interner");
    let (field_a, field_b) = (
        interner.lookup("a").expect("field"),
        interner.lookup("b").expect("field"),
    );
    let label_rows = *db.label_counts().expect("counts").get("S").expect("S") as f64;
    let engine = db.engine_handle();
    let (stale, costs) = {
        let (snap, _pin) = engine.pin_latest_snapshot();
        let reader = Reader {
            engine: &engine,
            snap,
            shard: shard_of(&engine, snap),
        };
        let cal = Pair {
            a: locate_value(&engine, snap, S_MARK, 2),
            b: locate_value(&engine, snap, S_MARK + 1, 2),
            field_a,
            field_b,
            value_a: 2,
            value_b: 2,
        };
        let out = (0..S_NODES).filter(|&i| s_values(i) == (2, 2)).count() as f64;
        (
            Joint::build(&reader, &ids, field_a, field_b),
            calibrate(&reader, &cal, 10_000.0, out),
        )
    };
    let kept = parking_lot::Mutex::new(stale.clone());
    let movers: Vec<usize> = (0..S_NODES)
        .filter(|&i| s_values(i).0 == 3)
        .take(10_000)
        .collect();
    let ctx = Ctx {
        engine: &engine,
        field_a,
        field_b,
        label_rows,
        costs,
        stale: &stale,
        kept: &kept,
    };
    let stop = AtomicBool::new(false);
    let mut to_one = true;
    println!(
        "== concurrent: a writer moves {} nodes a = 3 <-> a = 1, {C_CHUNK} per commit, while plans are chosen and run",
        movers.len()
    );
    c_phase(&ctx, "quiet, flushed", |t, p| c_round(&ctx, t, p));
    let rate = |(moved, spent, upkeep): (usize, Duration, Duration)| {
        format!(
            "{:.0} nodes/s committed ({moved} moved, {spent:.1?} in commits), kept upkeep {:.2?} per node",
            moved as f64 / spent.as_secs_f64(),
            upkeep / moved.max(1) as u32
        )
    };
    let alone = write_until(
        &mut db,
        &movers,
        &mut to_one,
        &kept,
        &stop,
        C_ROUND_WRITES,
        Duration::ZERO,
    );
    println!("   writer alone: {}", rate(alone));
    c_phase(&ctx, "quiet, after writes", |t, p| c_round(&ctx, t, p));
    // Each round gets a writer of its own, paced at one commit per
    // C_PACE and bounded by a budget, so it writes through the round while
    // the versions it leaves stay bounded; a round that outlasts the budget
    // is counted as not fully overlapped.
    let (mut beside, mut overlapped) = ((0usize, Duration::ZERO, Duration::ZERO), 0usize);
    c_phase(&ctx, "writer running", |t, p| {
        stop.store(false, Ordering::Relaxed);
        let (moved, spent, upkeep) = std::thread::scope(|s| {
            let writer = s.spawn(|| {
                write_until(
                    &mut db,
                    &movers,
                    &mut to_one,
                    &kept,
                    &stop,
                    C_ROUND_WRITES,
                    C_PACE,
                )
            });
            c_round(&ctx, t, p);
            stop.store(true, Ordering::Relaxed);
            writer.join().expect("writer")
        });
        overlapped += usize::from(moved < C_ROUND_WRITES);
        beside = (beside.0 + moved, beside.1 + spent, beside.2 + upkeep);
    });
    println!(
        "   writer beside the reader: {}; writing through the whole round in {overlapped} of {C_ROUNDS} rounds",
        rate(beside)
    );
}

/// A join graph for the search-space part: base cardinalities and the
/// selectivity of each edge.
struct JoinGraph {
    card: Vec<f64>,
    adj: Vec<u32>,
    sel: Vec<Vec<f64>>,
}

impl JoinGraph {
    /// `k` relations of 10^2..10^6 rows (fixed generator), linked as a chain,
    /// a star or a clique; each edge a key join, selectivity 1 / larger side.
    fn new(shape: &str, k: usize) -> Self {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64 ^ k as u64;
        let card: Vec<f64> = (0..k)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                10f64.powf(2.0 + 4.0 * ((seed >> 11) as f64 / (1u64 << 53) as f64))
            })
            .collect();
        let mut adj = vec![0u32; k];
        let mut sel = vec![vec![1.0; k]; k];
        let mut link = |i: usize, j: usize| {
            adj[i] |= 1 << j;
            adj[j] |= 1 << i;
            let s = 1.0 / card[i].max(card[j]);
            sel[i][j] = s;
            sel[j][i] = s;
        };
        match shape {
            "chain" => (1..k).for_each(|i| link(i - 1, i)),
            "star" => (1..k).for_each(|i| link(0, i)),
            _ => (0..k).for_each(|i| (i + 1..k).for_each(|j| link(i, j))),
        }
        Self { card, adj, sel }
    }

    fn neighbours(&self, set: u32) -> u32 {
        let mut out = 0;
        let mut m = set;
        while m != 0 {
            out |= self.adj[m.trailing_zeros() as usize];
            m &= m - 1;
        }
        out & !set
    }

    fn connected(&self, set: u32) -> bool {
        let mut seen = set.isolate_lowest_one();
        loop {
            let next = (seen | self.neighbours(seen)) & set;
            if next == seen {
                return seen == set;
            }
            seen = next;
        }
    }

    /// Rows of joining two disjoint sets of known rows.
    fn joined(&self, x: u32, cx: f64, y: u32, cy: f64) -> f64 {
        let mut rows = cx * cy;
        let mut m = x;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            let mut n = y & self.adj[i];
            while n != 0 {
                rows *= self.sel[i][n.trailing_zeros() as usize];
                n &= n - 1;
            }
            m &= m - 1;
        }
        rows
    }

    /// Exhaustive bushy enumeration over connected subsets without cross
    /// products (DPsub), cost = sum of intermediate rows: the pairs costed
    /// and the optimal cost.
    fn exhaustive(&self) -> (u64, f64) {
        let n = 1usize << self.card.len();
        let mut rows = vec![0.0f64; n];
        let mut cost = vec![f64::INFINITY; n];
        let mut conn = vec![false; n];
        let mut pairs = 0u64;
        for s in 1..n {
            let set = s as u32;
            let i = set.trailing_zeros() as usize;
            let rest = set & (set - 1);
            rows[s] = if rest == 0 {
                self.card[i]
            } else {
                self.joined(1 << i, self.card[i], rest, rows[rest as usize])
            };
            conn[s] = self.connected(set);
            if !conn[s] {
                continue;
            }
            if rest == 0 {
                cost[s] = 0.0;
                continue;
            }
            let mut s1 = (set - 1) & set;
            while s1 != 0 {
                let s2 = set ^ s1;
                if s1 < s2
                    && conn[s1 as usize]
                    && conn[s2 as usize]
                    && self.neighbours(s1) & s2 != 0
                {
                    pairs += 1;
                    let c = cost[s1 as usize] + cost[s2 as usize] + rows[s];
                    if c < cost[s] {
                        cost[s] = c;
                    }
                }
                s1 = (s1 - 1) & set;
            }
        }
        (pairs, cost[n - 1])
    }

    /// Greedy operator ordering: join the connected pair with the fewest
    /// result rows until one plan is left; the pairs costed and the cost.
    fn greedy(&self) -> (u64, f64) {
        let mut parts: Vec<(u32, f64, f64)> = (0..self.card.len())
            .map(|i| (1u32 << i, self.card[i], 0.0))
            .collect();
        let mut pairs = 0u64;
        while parts.len() > 1 {
            let mut best: Option<(usize, usize, f64)> = None;
            for x in 0..parts.len() {
                for y in x + 1..parts.len() {
                    let ((mx, cx, _), (my, cy, _)) = (parts[x], parts[y]);
                    if self.neighbours(mx) & my == 0 {
                        continue;
                    }
                    pairs += 1;
                    let rows = self.joined(mx, cx, my, cy);
                    if best.is_none_or(|(_, _, b)| rows < b) {
                        best = Some((x, y, rows));
                    }
                }
            }
            let (x, y, rows) = best.expect("a connected pair");
            let joined = (
                parts[x].0 | parts[y].0,
                rows,
                parts[x].2 + parts[y].2 + rows,
            );
            // y > x, so removing y leaves x in place.
            parts.swap_remove(y);
            parts[x] = joined;
        }
        (pairs, parts[0].2)
    }
}

/// The search space of join ordering: pairs costed and planning time of the
/// exhaustive enumeration (the broad approach) against greedy ordering (the
/// cheapest bounded one), and the plan cost greedy gives up.
fn search() {
    println!("== join-order search, cost = sum of intermediate rows");
    for shape in ["chain", "star", "clique"] {
        for k in [4usize, 6, 8, 10, 12, 14] {
            let graph = JoinGraph::new(shape, k);
            let (dp_pairs, dp_cost) = graph.exhaustive();
            let (g_pairs, g_cost) = graph.greedy();
            let dp_time = time(|| graph.exhaustive());
            let g_time = time(|| graph.greedy());
            println!(
                "   {shape:<6} k={k:>2}  exhaustive {dp_pairs:>9} pairs {dp_time:>9.1?}  greedy {g_pairs:>4} pairs {g_time:>8.1?}  greedy/optimal cost {:.3}",
                g_cost / dp_cost
            );
        }
    }
}

/// A hot range grows in the memtable: the lsm estimate of it, the cheap
/// policy's check and a bounded probe of it, against its size.
fn hot_range() {
    let dir = tempfile::tempdir_in(".").expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE INDEX hh ON :H(h)")
        .expect("index");
    db.execute_cypher("CREATE (:H {h: -7})").expect("marker");
    for start in (0..20_000).step_by(5_000) {
        db.execute_cypher(&format!(
            "UNWIND range({start}, {}) AS i CREATE (:H {{h: i % 10}})",
            start + 4_999
        ))
        .expect("base");
    }
    db.engine()
        .persist_partition(Partition::Idx)
        .expect("flush");
    println!("== hot range: 20 000 flushed entries, h = 1 grows in the memtable");
    let mut grown = 0usize;
    for target in [0usize, 2_000, 10_000, 40_000] {
        while grown < target {
            db.execute_cypher(&format!(
                "UNWIND range(1, {}) AS i CREATE (:H {{h: 1}})",
                (target - grown).min(5_000)
            ))
            .expect("hot");
            grown += (target - grown).min(5_000);
        }
        let engine = db.engine();
        let (snap, _pin) = engine.pin_latest_snapshot();
        let list = locate_value(engine, snap, -7, 1);
        let reader = Reader {
            engine,
            snap,
            shard: shard_of(engine, snap),
        };
        let tree = engine.tree(Partition::Idx).expect("tree");
        let est = time(|| estimate(engine, snap, &list));
        let check = time(|| memtable_empty(engine));
        let probe = time(|| reader.entries(&list).take(PROBE + 1).count());
        println!(
            "   fresh h=1 {:>6}: memtable {:>6} entries ({} sealed)  lsm estimate {:>9.1?} -> {:>6} rows  cheap check {:>7.1?}  probe {} entries {:>8.1?}",
            grown,
            tree.active_memtable().len(),
            tree.sealed_memtable_count(),
            est,
            estimate(engine, snap, &list) as u64,
            check,
            PROBE + 1,
            probe,
        );
    }
}

/// [`locate`] for an index whose marker is `mark`, at value `value`.
fn locate_value(engine: &StorageEngine, snap: u64, mark: i64, value: i64) -> List {
    let mut list = locate(engine, snap, mark);
    let head = entries_prefix(GenerationId::from_raw(0)).len();
    let tail = entry_value_prefix(
        GenerationId::from_raw(0),
        &encode_tuple(&[Value::Int(value)]).expect("tuple"),
    )[head..]
        .to_vec();
    list.logical.truncate(head);
    list.logical.extend_from_slice(&tail);
    list.physical.truncate(head);
    list.physical.extend_from_slice(&tail);
    list
}

fn main() {
    let only = std::env::var("PLANNER_PATHS").ok();
    let part = |name: &str| only.is_none() || only.as_deref() == Some(name);
    if part("sequence") {
        sequence();
    }
    if part("drift") {
        drift();
    }
    if part("concurrent") {
        concurrent();
    }
    if part("search") {
        search();
    }
    if part("cases") {
        let dir = tempfile::tempdir_in(".").expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        let ids = load(&mut db);
        state(&db, &ids, "as loaded");
        db.engine()
            .persist_partition(Partition::Idx)
            .expect("flush");
        db.engine()
            .persist_partition(Partition::Node)
            .expect("flush");
        state(&db, &ids, "flushed");
    }
    if part("hot") {
        hot_range();
    }
}
