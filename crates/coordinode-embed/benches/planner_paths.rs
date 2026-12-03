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
//! range estimates, and a fresh choice per execution.
//!
//! Costs per entry read, record read and seek are calibrated on this run.
//! Cases vary the list lengths at a fixed overlap and the overlap at equal
//! lengths, once with the index in memtables and once flushed. A last case
//! grows a hot range in the memtable and times the lsm estimate, the cheap
//! policy's check and the bounded probe against its size.
//!
//! Run: cargo bench -p coordinode-embed --bench planner_paths
//! (`PLANNER_PATHS=cases|hot|sequence` runs one part only).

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

    /// The record of node `id`, and whether its field `field` holds `want`.
    fn doc_holds(&self, id: u64, field: u32, want: i64) -> bool {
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
        let record = NodeRecord::from_msgpack(body).expect("record");
        record.get(field) == Some(&Value::Int(want))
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
    let known = match estimated(engine, reader.snap, pair, label_rows, costs, limit, gate) {
        Ok(choice) => return choice,
        Err(known) => known,
    };
    // The probe reads both lists in node order, as a merge would, and stops
    // as soon as `limit` nodes are in both: a page found within the probe is
    // the answer, read once. Otherwise each list is read on to `PROBE + 1`
    // entries (or its end) for the estimates below.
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
        return Choice {
            path: PathKind::Merge,
            la: Len::AtLeast(xs.len() as f64),
            lb: Len::AtLeast(ys.len() as f64),
            probed,
            xs,
            ys,
            a_done: x.is_none(),
            b_done: y.is_none(),
        };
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
    from_prefixes(xs, ys, done, known, label_rows, costs, limit)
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
    let ids: HashMap<i64, u64> = db
        .execute_cypher("MATCH (n:S) RETURN n.i AS i, id(n) AS id")
        .expect("ids")
        .iter()
        .map(|row| match (row.get("i"), row.get("id")) {
            (Some(Value::Int(i)), Some(Value::Int(id))) => (*i, *id as u64),
            other => panic!("i and id expected: {other:?}"),
        })
        .collect();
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
                _ => {
                    let choice = probe(engine, &reader, pair, label_rows, costs, lim, true);
                    (run_reusing(&reader, pair, &choice, limit).0, choice.path)
                }
            }
        };
        for name in ["static", "first", "class", "each"] {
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
                "   {page_name:<10} policy {name:<6} sequence {:>9.1?}  regret {:>6.2}  paths {chosen:?}",
                total,
                total.as_secs_f64() / best_total.as_secs_f64(),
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
    if only.is_none() || only.as_deref() == Some("sequence") {
        sequence();
    }
    if only.as_deref() == Some("sequence") {
        return;
    }
    if only.as_deref() != Some("hot") {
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
    if only.as_deref() != Some("cases") {
        hot_range();
    }
}
