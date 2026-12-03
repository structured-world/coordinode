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
//! Two selection policies choose among the same paths, their own cost
//! counted:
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
//! Costs per entry read, record read and seek are calibrated on this run.
//! Cases vary the list lengths at a fixed overlap and the overlap at equal
//! lengths, once with the index in memtables and once flushed. A last case
//! grows a hot range in the memtable and times the lsm estimate, the cheap
//! policy's check and the bounded probe against its size.
//!
//! Run: cargo bench -p coordinode-embed --bench planner_paths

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

    /// The record of node `id`, and whether its field `field` holds 1.
    fn doc_holds(&self, id: u64, field: u32) -> bool {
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
        record.get(field) == Some(&Value::Int(1))
    }

    fn read_docs(&self, ids: &[u64], field: u32, work: &mut Work) {
        for &id in ids {
            assert!(self.doc_holds(id, field), "a match holds the other field");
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
    /// rest is read after its last node, unless the probe reached the end.
    fn resumed<'s>(
        &'s self,
        list: &'s List,
        probed: &'s [u64],
    ) -> Box<dyn Iterator<Item = u64> + 's> {
        if probed.len() <= PROBE {
            return Box::new(probed.iter().copied());
        }
        let kept = &probed[..PROBE];
        Box::new(
            kept.iter()
                .copied()
                .chain(self.entries_after(list, kept[PROBE - 1])),
        )
    }

    /// `driver` entries, each record read and `other_field` checked.
    fn residual(&self, driver: &List, other_field: u32, limit: usize) -> (Vec<u64>, Work) {
        self.residual_over(self.entries(driver), other_field, limit)
    }

    fn residual_over(
        &self,
        ids: impl Iterator<Item = u64>,
        other_field: u32,
        limit: usize,
    ) -> (Vec<u64>, Work) {
        let mut work = Work::default();
        let mut out = Vec::new();
        for id in ids {
            work.keys += 1;
            work.docs += 1;
            if self.doc_holds(id, other_field) {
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
    fn merge(&self, a: &List, b: &List, field: u32, limit: usize) -> (Vec<u64>, Work) {
        self.merge_over(self.entries(a), self.entries(b), field, limit)
    }

    fn merge_over(
        &self,
        mut xs: impl Iterator<Item = u64>,
        mut ys: impl Iterator<Item = u64>,
        field: u32,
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
        self.read_docs(&out, field, &mut work);
        (out, work)
    }

    /// `driver` walked, each node looked up in `other` by a seek, then the
    /// matches' records read.
    fn seek(&self, driver: &List, other: &List, field: u32, limit: usize) -> (Vec<u64>, Work) {
        self.seek_over(self.entries(driver), other, field, limit)
    }

    fn seek_over(
        &self,
        ids: impl Iterator<Item = u64>,
        other: &List,
        field: u32,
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
        self.read_docs(&out, field, &mut work);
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

/// The two fields and two lists of a case.
struct Pair {
    a: List,
    b: List,
    field_a: u32,
    field_b: u32,
}

fn run(reader: &Reader<'_>, pair: &Pair, path: PathKind, limit: usize) -> (Vec<u64>, Work) {
    match path {
        PathKind::ResidualA => reader.residual(&pair.a, pair.field_b, limit),
        PathKind::ResidualB => reader.residual(&pair.b, pair.field_a, limit),
        PathKind::Merge => reader.merge(&pair.a, &pair.b, pair.field_a, limit),
        PathKind::SeekA => reader.seek(&pair.a, &pair.b, pair.field_a, limit),
        PathKind::SeekB => reader.seek(&pair.b, &pair.a, pair.field_a, limit),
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
        return Choice {
            path: PathKind::ResidualA,
            la: Len::Unknown,
            lb: Len::Unknown,
            probed: 0,
            xs: Vec::new(),
            ys: Vec::new(),
        };
    }
    let (la, lb) = (
        estimate(engine, snap, &pair.a),
        estimate(engine, snap, &pair.b),
    );
    let out = la * lb / label_rows;
    let (path, _, _) = cheapest(costs, la, lb, out, limit);
    Choice {
        path,
        la: Len::Estimate(la),
        lb: Len::Estimate(lb),
        probed: 0,
        xs: Vec::new(),
        ys: Vec::new(),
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
    let known = memtable_empty(engine).then(|| {
        (
            estimate(engine, reader.snap, &pair.a),
            estimate(engine, reader.snap, &pair.b),
        )
    });
    if let Some((la, lb)) = known {
        let (path, best, second) = cheapest(costs, la, lb, la * lb / label_rows, limit);
        let probe_cost = 2.0 * PROBE as f64 * costs.key;
        if second >= 4.0 * best || (gate && best < probe_cost) {
            return Choice {
                path,
                la: Len::Estimate(la),
                lb: Len::Estimate(lb),
                probed: 0,
                xs: Vec::new(),
                ys: Vec::new(),
            };
        }
    }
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
    let probed = xs.len() + ys.len();
    let len_of = |ids: &[u64], est: Option<f64>| {
        if ids.len() <= PROBE {
            Len::Exact(ids.len() as f64)
        } else {
            Len::AtLeast(est.unwrap_or(0.0).max(ids.len() as f64))
        }
    };
    let la = len_of(&xs, known.map(|k| k.0));
    let lb = len_of(&ys, known.map(|k| k.1));
    // Overlap density over the node range both probes cover: up to the last
    // probed node of a list that reached the cap, everywhere for one that
    // did not.
    let reach = |ids: &[u64]| {
        if ids.len() <= PROBE {
            u64::MAX
        } else {
            ids[PROBE - 1]
        }
    };
    let shared = reach(&xs).min(reach(&ys));
    let xs_in: BTreeSet<u64> = xs.iter().copied().filter(|&id| id <= shared).collect();
    let ys_in: Vec<u64> = ys.iter().copied().filter(|&id| id <= shared).collect();
    let both = ys_in.iter().filter(|id| xs_in.contains(id)).count() as f64;
    let smaller_in = xs_in.len().min(ys_in.len()).max(1) as f64;
    // A list known only from below is priced at its upper bound, the label's
    // rows, unless an estimate says more: a lower bound is not a length, and
    // pricing a walk of it at the cap would favour walking an unbounded list.
    // Without an estimate, the probe extrapolates: `PROBE` entries covered
    // the node range up to their last id, so the list holds about `PROBE`
    // times the label's span over that coverage. The span is taken as the
    // label's rows, which assumes the label's node ids are dense.
    let first_id = xs.first().copied().min(ys.first().copied()).unwrap_or(0);
    let walk = |len: Len, est: Option<f64>, ids: &[u64]| match len {
        Len::AtLeast(_) => est.unwrap_or_else(|| {
            let covered = (ids[PROBE - 1].saturating_sub(first_id) + 1) as f64;
            (PROBE as f64 * label_rows / covered).min(label_rows)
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
    }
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
    let a = || reader.resumed(&pair.a, &choice.xs);
    let b = || reader.resumed(&pair.b, &choice.ys);
    match choice.path {
        PathKind::ResidualA => reader.residual_over(a(), pair.field_b, limit),
        PathKind::ResidualB => reader.residual_over(b(), pair.field_a, limit),
        PathKind::Merge => reader.merge_over(a(), b(), pair.field_a, limit),
        PathKind::SeekA => reader.seek_over(a(), &pair.b, pair.field_a, limit),
        PathKind::SeekB => reader.seek_over(b(), &pair.a, pair.field_a, limit),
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
        })
        .collect();

    // Calibration on the 5000/5000, 2500 case: an entry from a full scan of
    // A, a record from the residual path over A, a seek from the seek path
    // walking A.
    let cal = &pairs[9];
    let la = CASES[9].la as f64;
    let scan = time(|| reader.entries(&cal.a).count()).as_secs_f64();
    let residual = time(|| run(&reader, cal, PathKind::ResidualA, usize::MAX)).as_secs_f64();
    let seek = time(|| run(&reader, cal, PathKind::SeekA, usize::MAX)).as_secs_f64();
    let key = scan / la;
    let doc = (residual - scan) / la;
    let out = CASES[9].overlap as f64;
    let costs = Costs {
        key,
        doc,
        seek: ((seek - scan - out * doc) / la).max(0.0),
    };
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
