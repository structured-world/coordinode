//! A group moves to a new engine format by majority, on real server
//! processes: members are updated one at a time under a continuous read and
//! write workload, no acknowledged write is lost, reads are served
//! throughout, every member catches up, one leader is left at the end, and
//! the move's own write pause lies on the completing member's update.
//!
//! Write pauses besides the move's own are reported, each with what the
//! members and the host waited in it, and do not fail the move. The three
//! members run on one host, so a host that stalls stalls the whole group;
//! the report tells such a pause from one the host does not account for.
//!
//! The server binary must be built with its `test-format-bump` feature (a
//! workspace build with `--all-features`): `COORDINODE_TEST_ENGINE_FORMAT_BUMP`
//! then raises the engine format version a process runs.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server --features test-format-bump
//! cargo nextest run -P cluster -p coordinode-integration --features test-format-bump --test version_moves
//! ```

#![cfg(feature = "test-format-bump")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use coordinode_integration::harness::{
    CoordinodeProcess, free_port, start_cluster_member_expecting_refusal_with_env,
};
use coordinode_integration::proto::admin::{
    GetClusterStatusRequest, JoinNodeRequest, NodeRole,
    cluster_service_client::ClusterServiceClient,
};
use coordinode_integration::proto::common::{PropertyValue, property_value::Value as Pv};
use coordinode_integration::proto::query::{
    ExecuteCypherRequest, cypher_service_client::CypherServiceClient,
};
use coordinode_integration::proto::replication::{
    Journal, ReadConcern, WriteConcern, WriteConcernMode, write_concern::W,
};

const BUMP: &str = "COORDINODE_TEST_ENGINE_FORMAT_BUMP";

fn at(bump: &str) -> [(&str, &str); 1] {
    [(BUMP, bump)]
}

/// The engine format a member's report says it runs.
fn engine_of(member: &CoordinodeProcess) -> u64 {
    member.version_report()["pair"]["engine"]
        .as_u64()
        .expect("the report names the engine format")
}

async fn channel(port: u16, timeout: Duration) -> Option<tonic::transport::Channel> {
    tonic::transport::Endpoint::from_shared(format!("http://[::1]:{port}"))
        .expect("endpoint")
        .connect_timeout(Duration::from_millis(500))
        .timeout(timeout)
        .connect()
        .await
        .ok()
}

async fn cypher_client(
    port: u16,
) -> Option<CypherServiceClient<coordinode_integration::harness::NamedChannel>> {
    Some(CypherServiceClient::with_interceptor(
        channel(port, Duration::from_secs(5)).await?,
        coordinode_integration::harness::NameNamespace,
    ))
}

/// The leader and term the member at `port` reports, if it answers.
async fn leadership_of(port: u16) -> Option<(String, u64)> {
    let mut client = ClusterServiceClient::new(channel(port, Duration::from_millis(300)).await?);
    let status = client
        .get_cluster_status(GetClusterStatusRequest {})
        .await
        .ok()?
        .into_inner();
    Some((status.leader_id, status.raft_term))
}

/// One write attempt: its sequence number and the member it was sent to.
/// The workload sends each number to every member, so a number may land
/// more than once; each attempt is its own node, told apart by `via`.
type Attempt = (i64, u16);

/// Create node `seq` of `:Move` on the member at `port`, marked as sent
/// there, acknowledged at majority with the journal; why not when it is
/// refused.
async fn write_seq(port: u16, seq: i64) -> Result<(), String> {
    let mut client = cypher_client(port)
        .await
        .ok_or_else(|| "no connection".to_string())?;
    let mut parameters = HashMap::new();
    parameters.insert(
        "seq".to_string(),
        PropertyValue {
            value: Some(Pv::IntValue(seq)),
        },
    );
    parameters.insert(
        "via".to_string(),
        PropertyValue {
            value: Some(Pv::IntValue(i64::from(port))),
        },
    );
    client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (:Move {seq: $seq, via: $via})".to_string(),
            parameters,
            read_preference: 0,
            read_concern: None,
            write_concern: Some(WriteConcern {
                w: Some(W::Mode(WriteConcernMode::Majority as i32)),
                journal: Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await
        .map(drop)
        .map_err(|status| format!("{:?}: {}", status.code(), status.message()))
}

/// The `:Move` sequence numbers the member at `port` holds, read locally
/// from itself; why not when it does not answer.
async fn local_seqs(port: u16) -> Result<BTreeSet<i64>, String> {
    Ok(local_attempts(port)
        .await?
        .into_iter()
        .map(|(seq, _)| seq)
        .collect())
}

/// Every `:Move` attempt the member at `port` holds, read locally from
/// itself; why not when it does not answer.
async fn local_attempts(port: u16) -> Result<BTreeSet<Attempt>, String> {
    let mut client = cypher_client(port)
        .await
        .ok_or_else(|| "no connection".to_string())?;
    let rows = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:Move) RETURN n.seq AS seq, n.via AS via".to_string(),
            parameters: HashMap::new(),
            read_preference: 5, // NEAREST: answered where the request lands
            read_concern: Some(ReadConcern {
                level: 1, // LOCAL
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        })
        .await
        .map_err(|status| format!("{:?}: {}", status.code(), status.message()))?
        .into_inner()
        .rows;
    Ok(rows
        .iter()
        .map(|row| match (&row.values[0].value, &row.values[1].value) {
            (Some(Pv::IntValue(seq)), Some(Pv::IntValue(via))) => {
                (*seq, u16::try_from(*via).expect("a via is a port"))
            }
            other => panic!("unexpected attempt {other:?}"),
        })
        .collect())
}

/// The acknowledged attempts `held` lacks. Every attempt counts on its own:
/// another attempt at the same number, acknowledged or not, does not stand
/// in for it.
fn lost_attempts(acked: &BTreeSet<Attempt>, held: &BTreeSet<Attempt>) -> Vec<Attempt> {
    acked.difference(held).copied().collect()
}

async fn wait_for_voters(client: &mut ClusterServiceClient<tonic::transport::Channel>, n: usize) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        if let Ok(resp) = client.get_cluster_status(GetClusterStatusRequest {}).await {
            let s = resp.into_inner();
            let voters = s
                .nodes
                .iter()
                .filter(|m| m.role != NodeRole::Learner as i32)
                .count();
            if s.nodes.len() == n && voters == n {
                return;
            }
        }
        assert!(Instant::now() < deadline, "no group of {n} voters");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Three members at format bump 0, member 1 leading.
async fn group_of_three() -> ([CoordinodeProcess; 3], [u16; 3]) {
    let ports = [free_port(), free_port(), free_port()];
    let [p1, p2, p3] = ports;
    let m1 = CoordinodeProcess::start_cluster_member_with_env(1, p1, &[p2, p3], &at("0")).await;
    let m2 = CoordinodeProcess::start_cluster_member_with_env(2, p2, &[p1, p3], &at("0")).await;
    let m3 = CoordinodeProcess::start_cluster_member_with_env(3, p3, &[p1, p2], &at("0")).await;
    let mut leader = m1.cluster_client().await;
    for (id, member) in [(2u64, &m2), (3u64, &m3)] {
        leader
            .join_node(JoinNodeRequest {
                node_id: id,
                address: member.member_addr(),
                pre_seeded: false,
                node_identity: member.member_identity(),
            })
            .await
            .unwrap_or_else(|e| panic!("join {id}: {e}"));
        wait_for_voters(&mut leader, usize::try_from(id).expect("small")).await;
    }
    ([m1, m2, m3], ports)
}

fn peers_of(ports: [u16; 3], i: usize) -> Vec<u16> {
    ports
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(|(_, p)| *p)
        .collect()
}

/// What the workload saw: every acknowledged write with when it was
/// acknowledged, and every local read a member refused with when.
#[derive(Default)]
struct Observed {
    /// Every acknowledged attempt, with when it was acknowledged.
    acked: Vec<(Attempt, Instant)>,
    /// When the latest begun of the acknowledged attempts began.
    last_acked_began: Option<Instant>,
    /// Every local read a member refused: the member, when the request
    /// began and when it was refused, and why.
    refused_reads: Vec<(u16, Instant, Instant, String)>,
    /// Write attempts that took long or were refused: the member, when, how long, and
    /// how it ended. They tell a member that answered slowly from a group
    /// that did not write.
    slow_writes: Vec<(u16, Instant, Duration, Result<(), String>)>,
    /// Each change of the leadership a member reports.
    leadership: Vec<Seen>,
    /// The members' processes' waits, sampled.
    waits: Vec<Waited>,
    /// The test's own cgroup's I/O stall counter, sampled: when, and the
    /// microseconds some task of the group waited on I/O.
    group_io: Vec<(Instant, u64)>,
    /// The host's and the test's own CPU time, sampled together.
    cpu: Vec<CpuTime>,
}

impl Observed {
    /// `attempt`, begun at `began`, was acknowledged at `at`.
    fn acknowledged(&mut self, attempt: Attempt, began: Instant, at: Instant) {
        self.acked.push((attempt, at));
        self.last_acked_began = self.last_acked_began.max(Some(began));
    }

    /// Whether the group took a write begun after `since`. One begun before
    /// it and acknowledged after says only that the members of then
    /// committed it: its answer may arrive once they no longer write.
    fn wrote_since(&self, since: Instant) -> bool {
        self.last_acked_began.is_some_and(|began| began > since)
    }
}

/// CPU time so far, in microseconds summed over the host's CPUs: the time
/// the host's CPUs were busy and the time they existed, and the time spent
/// by the processes of the test's own cgroup (the test and every member, a
/// member shutting down included).
#[derive(Debug, Clone, Copy)]
struct CpuTime {
    at: Instant,
    host_busy_us: u64,
    host_total_us: u64,
    group_us: u64,
}

/// The CPU time read now (see [`CpuTime`]); `None` where the kernel keeps
/// no such counters.
#[cfg(target_os = "linux")]
fn cpu_time() -> Option<CpuTime> {
    // `/proc/stat` counts in clock ticks of USER_HZ, which Linux fixes at
    // 100 for user space.
    const US_PER_TICK: u64 = 10_000;
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    // "cpu  user nice system idle iowait irq softirq steal guest guest_nice";
    // guest time is already counted in user, so the sum stops at steal.
    let ticks: Vec<u64> = stat
        .lines()
        .next()?
        .strip_prefix("cpu ")?
        .split_whitespace()
        .take(8)
        .map(|field| field.parse().ok())
        .collect::<Option<_>>()?;
    let total: u64 = ticks.iter().sum();
    let idle = ticks.get(3)? + ticks.get(4)?;
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = cgroup.lines().find_map(|line| line.strip_prefix("0::"))?;
    let group_us = std::fs::read_to_string(format!("/sys/fs/cgroup{path}/cpu.stat"))
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("usage_usec "))?
        .trim()
        .parse()
        .ok()?;
    Some(CpuTime {
        at: Instant::now(),
        host_busy_us: total.checked_sub(idle)? * US_PER_TICK,
        host_total_us: total * US_PER_TICK,
        group_us,
    })
}

#[cfg(not(target_os = "linux"))]
fn cpu_time() -> Option<CpuTime> {
    None
}

/// During `from..to` (from `started`), the share of the host's CPUs that
/// were busy, and the share busy with processes outside the test's cgroup;
/// `None` without samples covering it.
fn cpu_shares(
    samples: &[CpuTime],
    started: Instant,
    (from, to): (Duration, Duration),
) -> Option<(f64, f64)> {
    let at = |sample: &CpuTime| sample.at.saturating_duration_since(started);
    let before = samples.iter().rev().find(|s| at(s) <= from)?;
    let after = samples.iter().find(|s| at(s) >= to)?;
    let busy = after.host_busy_us.checked_sub(before.host_busy_us)? as f64;
    let total = after.host_total_us.checked_sub(before.host_total_us)? as f64;
    let own = after.group_us.checked_sub(before.group_us)? as f64;
    // The two counters are read a moment apart, so the group's time can
    // exceed the host's busy time it is part of by that moment.
    (total > 0.0).then(|| (busy / total, (busy - own).max(0.0) / total))
}

/// Microseconds some task of this process's cgroup (v2) has waited on I/O
/// (its `io.pressure`, "some"). The members run as this process's children,
/// in its cgroup, so this is the I/O the test's own processes waited on,
/// not the host's. `None` where the kernel keeps no such counter.
#[cfg(target_os = "linux")]
fn group_io_stalled_us() -> Option<u64> {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = cgroup.lines().find_map(|line| line.strip_prefix("0::"))?;
    std::fs::read_to_string(format!("/sys/fs/cgroup{path}/io.pressure"))
        .ok()?
        .lines()
        .find(|line| line.starts_with("some"))?
        .split_whitespace()
        .find_map(|field| field.strip_prefix("total="))?
        .parse()
        .ok()
}

#[cfg(not(target_os = "linux"))]
fn group_io_stalled_us() -> Option<u64> {
    None
}

/// The share of `from..to` (from `started`) during which some task of the
/// test's cgroup waited on I/O, from the samples around it; `None` without
/// samples covering it.
fn group_io_share(
    samples: &[(Instant, u64)],
    started: Instant,
    (from, to): (Duration, Duration),
) -> Option<f64> {
    let at = |sample: &(Instant, u64)| sample.0.saturating_duration_since(started);
    let before = samples.iter().rev().find(|s| at(s) <= from)?;
    let after = samples.iter().find(|s| at(s) >= to)?;
    let wall = after.0.duration_since(before.0).as_micros() as f64;
    Some(after.1.checked_sub(before.1)? as f64 / wall)
}

/// A member's report of who leads, first seen in this form in the answer
/// received at `at`; the previous answered request was sent at `before`, and
/// the state it reported was read on the server no earlier, so the change
/// happened between the two.
#[derive(Debug, Clone)]
struct Seen {
    port: u16,
    before: Instant,
    at: Instant,
    /// The leader's node id, empty while the member knows none.
    leader: String,
    term: u64,
}

/// What a member's process had used and waited, summed over its threads, at
/// `at`: nanoseconds on a CPU, nanoseconds runnable but not running
/// (scheduler run-queue delay), and nanoseconds blocked on block I/O (kept
/// when the kernel's task delay accounting is on, else zero).
#[derive(Debug, Clone, Copy)]
struct Waited {
    port: u16,
    pid: u32,
    at: Instant,
    ran_ns: u64,
    queued_ns: u64,
    blocked_ns: u64,
    /// Bytes the process caused to be written to storage so far.
    written: u64,
}

/// Bytes process `pid` caused to be written to storage so far (its
/// `/proc/<pid>/io` `write_bytes`); `None` where the kernel keeps no such
/// count.
#[cfg(target_os = "linux")]
fn written_of(pid: u32) -> Option<u64> {
    std::fs::read_to_string(format!("/proc/{pid}/io"))
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("write_bytes:"))?
        .trim()
        .parse()
        .ok()
}

#[cfg(not(target_os = "linux"))]
fn written_of(_pid: u32) -> Option<u64> {
    None
}

/// Bytes the processes on `port` caused to be written to storage during
/// `from..to` (from `started`): a member restarted in it counts both of its
/// processes, the new one from its start (its count starts at zero), the
/// old one up to its last sample. `None` without samples in or around it.
fn written_during(
    samples: &[Waited],
    port: u16,
    started: Instant,
    (from, to): (Duration, Duration),
) -> Option<u64> {
    let at = |sample: &Waited| sample.at.saturating_duration_since(started);
    let mut pids: Vec<u32> = samples
        .iter()
        .filter(|s| s.port == port)
        .map(|s| s.pid)
        .collect();
    pids.dedup();
    let mut total = None;
    for pid in pids {
        let of = |s: &&Waited| s.port == port && s.pid == pid;
        let before = samples.iter().filter(of).rev().find(|s| at(s) <= from);
        let after = samples
            .iter()
            .filter(of)
            .find(|s| at(s) >= to)
            .or_else(|| samples.iter().rfind(of));
        let (Some(after), first) = (after, samples.iter().find(of)) else {
            continue;
        };
        // A process sampled first after the span, or gone before it, wrote
        // nothing in it.
        if first.is_some_and(|s| at(s) > to) || at(after) < from {
            continue;
        }
        let start = before.map_or(0, |s| s.written);
        *total.get_or_insert(0) += after.written.saturating_sub(start);
    }
    total
}

/// What process `pid` has run and waited so far, summed over its threads, as
/// (ran, queued, blocked) (see [`Waited`]); `None` where the kernel does not
/// report it.
#[cfg(target_os = "linux")]
fn waited_of(pid: u32) -> Option<(u64, u64, u64)> {
    // The kernel reports block-I/O delay in clock ticks of USER_HZ, which
    // Linux fixes at 100 for user space.
    const NS_PER_TICK: u64 = 10_000_000;
    let mut ran = 0u64;
    let mut queued = 0u64;
    let mut blocked = 0u64;
    for task in std::fs::read_dir(format!("/proc/{pid}/task")).ok()? {
        let task = task.ok()?.path();
        // schedstat: time on the CPU, time waiting on a run queue, slices.
        let schedstat = std::fs::read_to_string(task.join("schedstat")).ok()?;
        let mut fields = schedstat.split_whitespace();
        ran += fields.next()?.parse::<u64>().ok()?;
        queued += fields.next()?.parse::<u64>().ok()?;
        // stat field 42, delayacct_blkio_ticks; the fields after the
        // parenthesised name start at field 3.
        let stat = std::fs::read_to_string(task.join("stat")).ok()?;
        let after_name = stat.rsplit_once(')')?.1;
        let ticks: u64 = after_name.split_whitespace().nth(42 - 3)?.parse().ok()?;
        blocked += ticks * NS_PER_TICK;
    }
    Some((ran, queued, blocked))
}

#[cfg(not(target_os = "linux"))]
fn waited_of(_pid: u32) -> Option<(u64, u64, u64)> {
    None
}

/// How many CPUs the process on `port` kept busy on average during
/// `from..to` (from `started`), read from the samples of one process around
/// it; `None` without such samples.
fn cores_used(
    samples: &[Waited],
    port: u16,
    started: Instant,
    (from, to): (Duration, Duration),
) -> Option<f64> {
    let at = |sample: &Waited| sample.at.saturating_duration_since(started);
    let before = samples
        .iter()
        .rev()
        .find(|s| s.port == port && at(s) <= from)?;
    let after = samples.iter().find(|s| s.port == port && at(s) >= to)?;
    if before.pid != after.pid {
        return None;
    }
    let wall = after.at.duration_since(before.at).as_nanos() as f64;
    Some(after.ran_ns.checked_sub(before.ran_ns)? as f64 / wall)
}

/// The share of `from..to` (from `started`) that the process on `port`
/// spent waiting for CPU or for block I/O, summed over its threads, read
/// from the samples of one process around it; `None` without such samples
/// (the member was not running throughout, or the kernel reports no waits).
fn waited_share(
    samples: &[Waited],
    port: u16,
    started: Instant,
    (from, to): (Duration, Duration),
) -> Option<f64> {
    let at = |sample: &Waited| sample.at.saturating_duration_since(started);
    let before = samples
        .iter()
        .rev()
        .find(|s| s.port == port && at(s) <= from)?;
    let after = samples.iter().find(|s| s.port == port && at(s) >= to)?;
    if before.pid != after.pid {
        return None;
    }
    let wall = after.at.duration_since(before.at).as_nanos() as f64;
    let waited = (after.queued_ns.checked_sub(before.queued_ns)?
        + after.blocked_ns.checked_sub(before.blocked_ns)?) as f64;
    Some(waited / wall)
}

/// A pause beyond the move's own counts as the host's when, for at least
/// this share of it, some process of the test's own cgroup waited on I/O:
/// the disk the group shares stalled. A leader stopped or held inside the
/// group adds nothing to it, however loaded the host is meanwhile. Measured
/// on a CI host: a group at rest waits on I/O 0.005 to 0.03 of the time, a
/// pause with its leader stopped on a loaded host at most 0.017, and pauses
/// of commits slowed by the disk 0.15 to 0.33.
///
/// The leader's own waiting for CPU does not count: its run-queue delay,
/// summed over its threads, exceeds the whole pause even in the move's own
/// pause on an idle host, so it tells nothing apart. What the host's other
/// work takes does (see [`FOREIGN_CPU`]).
///
/// The wait is the whole group's, not the commit path's: a commit held
/// inside the group (a lock) while the group's disk stalls is taken for the
/// host's, and that attempt is retried. Such a defect fails the test only
/// when it occurs, masked this way, in every attempt: if the three attempts
/// were independent and each showed it with the same probability `p`, the
/// test would catch it with probability `p` cubed. The attempts are not
/// shown to be independent, so that figure holds only under that
/// assumption; it is not a measured sensitivity. Nothing read from outside
/// the process tells the two apart when the stall coincides, and the test
/// accepts this to stay green on a stalling disk. The same holds for
/// [`FOREIGN_CPU`] on a host busy with other work.
const HOST_STALLED: f64 = 0.1;

/// A pause beyond the move's own also counts as the host's when processes
/// outside the test's cgroup kept at least this share of the host's CPUs
/// busy during it: other work on a shared host starved the group. The
/// group's own processes are excluded, a member shutting down and the
/// test's own busy threads included, so a stall made inside the group is
/// not taken for the host's however busy the group keeps the CPUs.
/// Measured on a CI host: pauses under other work 0.96 to 0.99 of the
/// host's CPUs busy with the group's processes using under two of twelve,
/// and at most 0.4 of the CPUs busy in all, the group included, when
/// nothing else ran.
const FOREIGN_CPU: f64 = 0.5;

/// A leadership as members report it: the leader's node id and the term.
type Identity = (String, u64);

/// What was waited during one write pause.
struct PauseWaits {
    /// Who led into the pause.
    leader: Option<Identity>,
    /// The share of the pause the leader's process waited for CPU (or
    /// block I/O, where the kernel keeps it).
    leader_waited: Option<f64>,
    /// The share of the pause some process of the test's cgroup waited on
    /// I/O.
    group_io: Option<f64>,
    /// The share of the host's CPUs busy during the pause, and the share
    /// busy with processes outside the test's cgroup.
    host_cpu: Option<(f64, f64)>,
    /// How many CPUs each member's process kept busy during it.
    members_cores: Vec<(u16, Option<f64>)>,
    /// Bytes each member's process caused to be written to storage during
    /// it: which of them loaded the disk the group shares.
    members_written: Vec<(u16, Option<u64>)>,
}

impl std::fmt::Debug for PauseWaits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "led by {:?}: leader waited {:?}, group I/O {:?}, host CPUs busy (all, outside \
             the group) {:?}, cores used by member {:?}, bytes written by member {:?}",
            self.leader,
            self.leader_waited,
            self.group_io,
            self.host_cpu,
            self.members_cores,
            self.members_written
        )
    }
}

impl PauseWaits {
    /// Whether the group's disk held it back for [`HOST_STALLED`] of it, or
    /// other work kept [`FOREIGN_CPU`] of the host's CPUs busy. The leader's
    /// waits and the members' CPU use are shown, not counted.
    fn host_stalled(&self) -> bool {
        self.group_io.is_some_and(|share| share >= HOST_STALLED)
            || self
                .host_cpu
                .is_some_and(|(_, foreign)| foreign >= FOREIGN_CPU)
    }
}

/// Who led as of `at` (from `started`): the last leadership any member
/// reported by then, when it names one.
fn leader_as_of(seen: &[Seen], started: Instant, at: Duration) -> Option<Identity> {
    seen.iter()
        .filter(|s| s.at.saturating_duration_since(started) <= at && !s.leader.is_empty())
        .max_by_key(|s| s.at)
        .map(|s| (s.leader.clone(), s.term))
}

/// When the leadership changed hands after `since` (from `started`): the
/// span in which the member that leads afterwards first reported itself
/// leading under an identity (node and term) other than the one leading as
/// of `since`. Under openraft's advanced leader ids a new identity can keep
/// the term and change the node, so both are compared. `port_of` maps a
/// node id to its member's port.
fn hand_over(
    seen: &[Seen],
    started: Instant,
    since: Duration,
    port_of: impl Fn(&str) -> Option<u16>,
) -> Option<(Duration, Duration)> {
    let before = leader_as_of(seen, started, since);
    seen.iter()
        .filter(|s| s.at.saturating_duration_since(started) > since)
        .filter(|s| !s.leader.is_empty() && Some(s.port) == port_of(&s.leader))
        .filter(|s| before.as_ref() != Some(&(s.leader.clone(), s.term)))
        .min_by_key(|s| s.at)
        .map(|s| {
            (
                s.before.saturating_duration_since(started),
                s.at.saturating_duration_since(started),
            )
        })
}

/// Whether a refused local read is one the member was allowed to refuse:
/// the request was under way while the member was down, beginning before it
/// served again and ending after its update began. A request begun once the
/// member serves again is not.
fn refusal_allowed(
    windows: &[(u16, Instant, Instant)],
    port: u16,
    began: Instant,
    refused: Instant,
) -> bool {
    windows
        .iter()
        .any(|(p, from, to)| *p == port && began <= *to && refused >= *from)
}

/// How an attempt of the move went.
#[derive(Debug)]
enum Outcome {
    /// Correct, and the writes paused once, on the completing update.
    Single,
    /// Correct, with more pauses, each while the host was stalled.
    HostStalled(String),
    /// Correct, with a pause the host does not account for.
    Unexplained(String),
}

/// What one attempt showed: how it went, and, when it injected a stall, how
/// the write pauses over the stall's span were classified.
struct Attempted {
    outcome: Outcome,
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "the stalls are injected on Linux only")
    )]
    injected: Option<Injected>,
}

/// How the write pauses over an injected stall's span were classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Injected {
    /// No write pause overlapped the stall.
    NoPause,
    /// Every pause overlapping it was the host's.
    HostStalled,
    /// A pause overlapping it is one the host does not account for.
    Unexplained,
}

/// How the pauses overlapping `span` (from the first update's start) were
/// classified, from every pause and whether the host stalled it. A pause
/// elsewhere in the attempt says nothing of the injected stall.
fn judge_injection(
    pauses: &[(Duration, Duration)],
    host_stalled: &[bool],
    (from, to): (Duration, Duration),
) -> Injected {
    let over: Vec<bool> = pauses
        .iter()
        .zip(host_stalled)
        .filter(|((start, end), _)| *start <= to && *end >= from)
        .map(|(_, stalled)| *stalled)
        .collect();
    if over.is_empty() {
        Injected::NoPause
    } else if over.iter().all(|stalled| *stalled) {
        Injected::HostStalled
    } else {
        Injected::Unexplained
    }
}

/// A stall the test causes during the quiet stretch after the first update,
/// to check how attempts are classified. The stalls are caused only where
/// the kernel reports the waits to classify them by.
#[derive(Clone, Copy)]
enum Stall {
    None,
    /// The leader's process is not scheduled for this long, while busy
    /// threads contend every core of the host at the same time: a stall
    /// inside the group that coincides with a loaded host.
    #[cfg(target_os = "linux")]
    LeaderOnLoadedHost(Duration),
    /// The disk under every member's Raft log stalls for this long: each of
    /// its syncs first writes to the disk for a second (the server's test
    /// fault), so the members wait on real block I/O however fast the disk
    /// is; nothing of the group is stopped.
    #[cfg(target_os = "linux")]
    StalledDisk(Duration),
}

/// Keep every core of the host busy with `per_core` threads per core while
/// `during` runs.
#[cfg(target_os = "linux")]
async fn with_loaded_host<T>(per_core: usize, during: impl std::future::Future<Output = T>) -> T {
    let busy = Arc::new(AtomicBool::new(true));
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let spinners: Vec<_> = (0..per_core * cores)
        .map(|_| {
            let busy = Arc::clone(&busy);
            std::thread::spawn(move || {
                while busy.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            })
        })
        .collect();
    let out = during.await;
    busy.store(false, Ordering::Relaxed);
    for spinner in spinners {
        spinner.join().expect("spinner");
    }
    out
}

/// Wait until the workload has a write begun after `since` acknowledged: the
/// group writes again, and any pause it was in has ended.
async fn writes_resume(observed: &Mutex<Observed>, since: Instant) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if observed.lock().unwrap().wrote_since(since) {
            return;
        }
        if Instant::now() >= deadline {
            // What the members answered meanwhile, and whom they followed,
            // says why: each distinct outcome per member with its count.
            let observed = observed.lock().unwrap();
            let mut outcomes = std::collections::BTreeMap::<(u16, String), usize>::new();
            for (port, at, _, written) in &observed.slow_writes {
                if *at >= since {
                    let outcome = match written {
                        Ok(()) => "acked slowly".to_string(),
                        Err(why) => why.clone(),
                    };
                    *outcomes.entry((*port, outcome)).or_default() += 1;
                }
            }
            let leadership: Vec<String> = observed
                .leadership
                .iter()
                .filter(|seen| seen.at >= since)
                .map(|seen| {
                    format!(
                        "{} at {:?} sees leader {:?} term {}",
                        seen.port,
                        seen.at.duration_since(since),
                        seen.leader,
                        seen.term
                    )
                })
                .collect();
            panic!(
                "the group wrote nothing for a minute; attempts meanwhile {outcomes:?}; \
                 leadership changes {leadership:?}"
            );
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Write `seq` through the member at `port`, record how it went, and tell
/// `done` whether it was acknowledged.
async fn attempt_write(
    port: u16,
    seq: i64,
    observed: Arc<Mutex<Observed>>,
    done: tokio::sync::mpsc::UnboundedSender<bool>,
) {
    let at = Instant::now();
    let written = write_seq(port, seq).await;
    let took = at.elapsed();
    let ok = written.is_ok();
    {
        let mut observed = observed.lock().unwrap();
        // A refusal is kept however fast it came: a pause of quick refusals
        // says why as well.
        if took > Duration::from_millis(250) || !ok {
            observed.slow_writes.push((port, at, took, written));
        }
        if ok {
            observed.acknowledged((seq, port), at, Instant::now());
        }
    }
    // The round may have moved on; nobody to tell then.
    done.send(ok).ok();
}

/// Write one node after another through the members at `ports` until `stop`.
///
/// Each write goes to every member at once: the group writes as long as one
/// path does. An attempt held by a member that can no longer commit (a leader
/// whose followers moved on waits out its proposal timeout) must not hold the
/// next write back, or the workload would measure that timeout instead of the
/// group. Two members can hold at once (that leader and one just restarted),
/// so the next write starts once one attempt acknowledged, every attempt
/// finished, or `HELD` passed, whichever is first; held attempts keep running
/// and count if they land. Each attempt is its own node, and every
/// acknowledged one is checked on its own.
async fn keep_writing(ports: [u16; 3], stop: Arc<AtomicBool>, observed: Arc<Mutex<Observed>>) {
    const HELD: Duration = Duration::from_millis(300);
    let mut seq = 0i64;
    let mut stragglers = Vec::new();
    while !stop.load(Ordering::Acquire) {
        seq += 1;
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        for port in ports {
            stragglers.push(tokio::spawn(attempt_write(
                port,
                seq,
                Arc::clone(&observed),
                done_tx.clone(),
            )));
        }
        drop(done_tx);
        let held_until = tokio::time::Instant::now() + HELD;
        while let Ok(Some(false)) = tokio::time::timeout_at(held_until, done_rx.recv()).await {}
        stragglers.retain(|attempt| !attempt.is_finished());
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Attempts still held when the workload stops finish before the checks
    // read what was acknowledged.
    for attempt in stragglers {
        attempt.await.expect("write attempt");
    }
}

/// Read locally from each member in turn until `stop`, recording refusals.
async fn keep_reading(ports: [u16; 3], stop: Arc<AtomicBool>, observed: Arc<Mutex<Observed>>) {
    while !stop.load(Ordering::Acquire) {
        for port in ports {
            let began = Instant::now();
            if let Err(why) = local_seqs(port).await {
                observed
                    .lock()
                    .unwrap()
                    .refused_reads
                    .push((port, began, Instant::now(), why));
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Record each change of the leadership the member at `port` reports, until
/// `stop`.
async fn watch_leadership(port: u16, stop: Arc<AtomicBool>, observed: Arc<Mutex<Observed>>) {
    let mut last: Option<(String, u64)> = None;
    // When the previous answered request was sent: the state it reported may
    // have been read on the server any time after.
    let mut before = Instant::now();
    while !stop.load(Ordering::Acquire) {
        let asked = Instant::now();
        if let Some(now) = leadership_of(port).await {
            let at = Instant::now();
            if last.as_ref() != Some(&now) {
                observed.lock().unwrap().leadership.push(Seen {
                    port,
                    before,
                    at,
                    leader: now.0.clone(),
                    term: now.1,
                });
                last = Some(now);
            }
            before = asked;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Sample what the group's processes and the host used and waited, until
/// `stop`.
async fn sample_waits(
    pids: Arc<Mutex<HashMap<u16, u32>>>,
    stop: Arc<AtomicBool>,
    observed: Arc<Mutex<Observed>>,
) {
    while !stop.load(Ordering::Acquire) {
        let now: Vec<(u16, u32)> = pids
            .lock()
            .unwrap()
            .iter()
            .map(|(p, pid)| (*p, *pid))
            .collect();
        if let Some(stalled) = group_io_stalled_us() {
            observed
                .lock()
                .unwrap()
                .group_io
                .push((Instant::now(), stalled));
        }
        if let Some(cpu) = cpu_time() {
            observed.lock().unwrap().cpu.push(cpu);
        }
        for (port, pid) in now {
            if let Some((ran_ns, queued_ns, blocked_ns)) = waited_of(pid) {
                observed.lock().unwrap().waits.push(Waited {
                    port,
                    pid,
                    at: Instant::now(),
                    ran_ns,
                    queued_ns,
                    blocked_ns,
                    written: written_of(pid).unwrap_or(0),
                });
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The read and write load on a group, and the watch over the group under it,
/// from [`Workload::start`] to [`Workload::finish`].
struct Workload {
    stop: Arc<AtomicBool>,
    observed: Arc<Mutex<Observed>>,
    /// The processes the members run as now: a restart replaces one.
    pids: Arc<Mutex<HashMap<u16, u32>>>,
    /// Each running task, with what it does.
    tasks: Vec<(&'static str, tokio::task::JoinHandle<()>)>,
}

impl Workload {
    /// Load the members at `ports`, running as `pids`.
    fn start(ports: [u16; 3], pids: HashMap<u16, u32>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let observed = Arc::new(Mutex::new(Observed::default()));
        let pids = Arc::new(Mutex::new(pids));
        let shared = || (Arc::clone(&stop), Arc::clone(&observed));
        let mut tasks = Vec::new();
        let (stopped, seen) = shared();
        tasks.push(("writer", tokio::spawn(keep_writing(ports, stopped, seen))));
        let (stopped, seen) = shared();
        tasks.push(("reader", tokio::spawn(keep_reading(ports, stopped, seen))));
        // Each member is watched on its own: one slow to answer does not
        // delay what the others are seen to report.
        for port in ports {
            let (stopped, seen) = shared();
            tasks.push((
                "watcher",
                tokio::spawn(watch_leadership(port, stopped, seen)),
            ));
        }
        let (stopped, seen) = shared();
        tasks.push((
            "sampler",
            tokio::spawn(sample_waits(Arc::clone(&pids), stopped, seen)),
        ));
        Self {
            stop,
            observed,
            pids,
            tasks,
        }
    }

    /// The member at `port` runs as process `pid` from now on.
    fn runs_as(&self, port: u16, pid: u32) {
        self.pids.lock().unwrap().insert(port, pid);
    }

    /// Stop the load, wait for every task to end, and hand over what was
    /// seen, acknowledgements and leadership changes in the order of time.
    async fn finish(self) -> Observed {
        self.stop.store(true, Ordering::Release);
        for (what, task) in self.tasks {
            task.await.unwrap_or_else(|e| panic!("{what}: {e}"));
        }
        let mut observed = std::mem::take(&mut *self.observed.lock().unwrap());
        // Held attempts land out of order; the pause check reads acks in time.
        observed.acked.sort_by_key(|(_, at)| *at);
        observed.leadership.sort_by_key(|seen| seen.at);
        observed
    }
}

/// Cause `stall` in the group of `members`, the first of them at `port`, and
/// return once it is over.
#[cfg_attr(
    not(target_os = "linux"),
    expect(unused_variables, reason = "the stalls are injected on Linux only")
)]
async fn cause_stall(stall: Stall, members: [&CoordinodeProcess; 3], port: u16) {
    match stall {
        Stall::None => {}
        #[cfg(target_os = "linux")]
        Stall::LeaderOnLoadedHost(pause) => {
            let leader = leadership_of(port)
                .await
                .and_then(|(leader, _)| leader.parse::<u64>().ok())
                .expect("the group has a leader");
            let member = match leader {
                1 => members[0],
                2 => members[1],
                _ => members[2],
            };
            with_loaded_host(2, member.freeze_for(pause)).await;
        }
        #[cfg(target_os = "linux")]
        Stall::StalledDisk(pause) => {
            tokio::join!(
                members[0].stall_disk_for(pause),
                members[1].stall_disk_for(pause),
                members[2].stall_disk_for(pause)
            );
        }
    }
}

/// No acknowledged attempt is lost, and the member updated last catches up:
/// each acknowledged attempt is looked for on its own, on every member, which
/// then runs engine format `engine` and takes writes.
async fn check_every_member_caught_up(
    members: [(&CoordinodeProcess, u16); 3],
    observed: &Observed,
    engine: u64,
) {
    let acked: BTreeSet<Attempt> = observed.acked.iter().map(|(attempt, _)| *attempt).collect();
    assert!(
        acked.len() > 50,
        "the workload wrote ({} acks)",
        acked.len()
    );
    let deadline = Instant::now() + Duration::from_secs(40);
    for (member, port) in members {
        loop {
            let held = local_attempts(port).await.unwrap_or_default();
            let lost = lost_attempts(&acked, &held);
            if lost.is_empty() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "member on {port} lacks {} acknowledged attempts: {:?}",
                lost.len(),
                &lost[..lost.len().min(10)]
            );
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        let report = member.version_report();
        assert_eq!(engine_of(member), engine);
        assert!(report["read_only"].is_null(), "{report}");
    }
}

/// Reads are served throughout. The reads are local (read concern LOCAL,
/// answered where they land), which a member serves from its own state with no
/// quorum; it may refuse one only while it is `down`, so a refused request
/// must have been under way then.
fn check_reads_served(observed: &Observed, down: &[(u16, Instant, Instant)], started: Instant) {
    for (port, began, when, why) in &observed.refused_reads {
        assert!(
            refusal_allowed(down, *port, *began, *when),
            "member on {port} refused a local read while it was up: {why}; request {:?}..{:?}, downtime {:?}",
            began.duration_since(started),
            when.duration_since(started),
            down.iter()
                .map(|(p, from, to)| (*p, from.duration_since(started), to.duration_since(started)))
                .collect::<Vec<_>>()
        );
    }
}

/// How the slow or refused write attempts overlapping a pause went.
///
/// Attempts at a member that is down are refused by the hundred; only those
/// overlapping a pause say anything about it. Each member's distinct outcomes
/// are given with how many and the first and longest.
fn slow_writes_during(
    observed: &Observed,
    started: Instant,
    (from, to): (Duration, Duration),
) -> String {
    let mut outcomes: std::collections::BTreeMap<(u16, &str), (usize, Duration, Duration)> =
        std::collections::BTreeMap::new();
    for (port, at, took, written) in &observed.slow_writes {
        let begin = at.duration_since(started);
        if begin < to && begin + *took > from {
            let outcome = match written {
                Ok(()) => "acked",
                Err(why) => why.as_str(),
            };
            let entry = outcomes
                .entry((*port, outcome))
                .or_insert((0, begin, Duration::ZERO));
            entry.0 += 1;
            entry.2 = entry.2.max(*took);
        }
    }
    let outcomes: Vec<String> = outcomes
        .into_iter()
        .map(|((port, outcome), (count, first, longest))| {
            format!("{port} {count}x from {first:?} (longest {longest:?}): {outcome}")
        })
        .collect();
    format!("pause {from:?}..{to:?}: {outcomes:?}")
}

/// The member port of a node id: a node id is its place in `ports`, counted
/// from 1.
fn port_of(ports: [u16; 3], node: &str) -> Option<u16> {
    node.parse::<usize>()
        .ok()
        .and_then(|n| n.checked_sub(1))
        .and_then(|i| ports.get(i).copied())
}

/// What was waited in `pause`: the member that led into it, the share of the
/// pause its process waited for CPU (or block I/O), and the share the test's
/// own processes waited on I/O.
fn waits_during(
    observed: &Observed,
    ports: [u16; 3],
    started: Instant,
    pause: (Duration, Duration),
) -> PauseWaits {
    let leader = leader_as_of(&observed.leadership, started, pause.0);
    let leader_waited = leader
        .as_ref()
        .and_then(|(node, _)| port_of(ports, node))
        .and_then(|port| waited_share(&observed.waits, port, started, pause));
    PauseWaits {
        leader,
        leader_waited,
        group_io: group_io_share(&observed.group_io, started, pause),
        host_cpu: cpu_shares(&observed.cpu, started, pause),
        members_cores: ports
            .iter()
            .map(|port| (*port, cores_used(&observed.waits, *port, started, pause)))
            .collect(),
        members_written: ports
            .iter()
            .map(|port| {
                (
                    *port,
                    written_during(&observed.waits, *port, started, pause),
                )
            })
            .collect(),
    }
}

/// Whatever else happened, the group ends with one leader every member sees.
/// (Members are sampled, so this does not prove there never were two leaders;
/// under openraft's advanced leader ids two leaders of one term with different
/// node ids are allowed anyway, and safety of the acknowledged writes is what
/// [`check_every_member_caught_up`] verifies.) The members are asked now,
/// every one in each round, not taken from what they reported under the
/// load. `seen` describes the attempt.
async fn check_one_leader_left(ports: [u16; 3], seen: &str) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        let (a, b, c) = tokio::join!(
            leadership_of(ports[0]),
            leadership_of(ports[1]),
            leadership_of(ports[2])
        );
        let views = [a, b, c];
        if one_leader(&views) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "every member ends seeing the same leader: {views:?} of {ports:?}; {seen}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Whether every member answered and all name one leader in one term.
fn one_leader(views: &[Option<Identity>; 3]) -> bool {
    let [Some(first), rest @ ..] = views else {
        return false;
    };
    !first.0.is_empty() && rest.iter().all(|view| view.as_ref() == Some(first))
}

/// Move a group of three from format bump 0 to 1, member 3 first, member 2
/// completing the majority (killed when `kill_completing`), member 1 last,
/// under a continuous workload, with `stall` caused after the first update;
/// check what the move promises. Panics on any incorrect outcome.
async fn move_under_workload(kill_completing: bool, stall: Stall) -> Attempted {
    let ([m1, m2, m3], ports) = group_of_three().await;
    let base = engine_of(&m1);

    let workload = Workload::start(
        ports,
        HashMap::from([
            (ports[0], m1.pid()),
            (ports[1], m2.pid()),
            (ports[2], m3.pid()),
        ]),
    );
    tokio::time::sleep(Duration::from_secs(2)).await;

    // Each member is down from the start of its update until it serves
    // again; a read it refuses is allowed only then.
    let mut down: Vec<(u16, Instant, Instant)> = Vec::new();

    let started = Instant::now();
    let m3 = m3
        .restart_member(3, &peers_of(ports, 2), &at("1"), false)
        .await;
    down.push((ports[2], started, Instant::now()));
    workload.runs_as(ports[2], m3.pid());
    assert_eq!(
        engine_of(&m3),
        base + 1,
        "the server honours the format bump"
    );
    let injected = !matches!(stall, Stall::None);
    // A stall is caused in a quiet stretch: once the group writes again after
    // the first update, so the update's own pause ends before the stall's
    // span begins and is not judged as the stall's.
    if injected {
        writes_resume(&workload.observed, Instant::now()).await;
    }
    // The span the injected stall ran over, from the first update's start.
    let injected_from = started.elapsed();
    cause_stall(stall, [&m1, &m2, &m3], ports[0]).await;
    let injected_span = injected.then(|| (injected_from, started.elapsed()));
    // And the stall's pause ends before the completing update begins, so the
    // move's own pause does not run over the stall's span either.
    if injected {
        writes_resume(&workload.observed, Instant::now()).await;
    }
    tokio::time::sleep(Duration::from_secs(2)).await;

    let completing = Instant::now();
    let m2 = m2
        .restart_member(2, &peers_of(ports, 1), &at("1"), kill_completing)
        .await;
    let update_time = completing.elapsed();
    down.push((ports[1], completing, Instant::now()));
    workload.runs_as(ports[1], m2.pid());
    // The old leader is updated once the new majority writes, as a move is
    // carried out: until its election is over the group has no leader to
    // leave behind. How long that took is checked as the move's pause.
    writes_resume(&workload.observed, Instant::now()).await;
    tokio::time::sleep(Duration::from_secs(2)).await;

    let last = Instant::now();
    let m1 = m1
        .restart_member(1, &peers_of(ports, 0), &at("1"), false)
        .await;
    down.push((ports[0], last, Instant::now()));
    workload.runs_as(ports[0], m1.pid());
    tokio::time::sleep(Duration::from_secs(3)).await;
    // A pause is seen between two acknowledgements, so the load goes on
    // until one ends whatever pause it is in: none is cut off unseen.
    writes_resume(&workload.observed, Instant::now()).await;

    let stopped = Instant::now();
    let observed = workload.finish().await;
    check_every_member_caught_up(
        [(&m1, ports[0]), (&m2, ports[1]), (&m3, ports[2])],
        &observed,
        base + 1,
    )
    .await;
    check_reads_served(&observed, &down, started);

    // Write pauses: the move's own runs while the completing member
    // restarts. Away from it the workload acknowledges within a couple
    // hundred milliseconds even across the other restarts, and the pause
    // itself runs about a second, so half a second tells them apart.
    const PAUSE: Duration = Duration::from_millis(500);
    // Every gap between consecutive acknowledgements as (from, to), from
    // the first update's start, while the workload ran: once it stops it
    // sends nothing, and attempts still held land at their own pace.
    let while_running: Vec<&(Attempt, Instant)> = observed
        .acked
        .iter()
        .filter(|(_, at)| *at <= stopped)
        .collect();
    let gaps: Vec<(Duration, Duration)> = while_running
        .windows(2)
        .map(|w| {
            (
                w[0].1.duration_since(started),
                w[1].1.duration_since(started),
            )
        })
        .collect();
    let pauses: Vec<(Duration, Duration)> = gaps
        .iter()
        .copied()
        .filter(|(from, to)| *to - *from > PAUSE)
        .collect();
    let mut largest: Vec<Duration> = gaps.iter().map(|(from, to)| *to - *from).collect();
    largest.sort_unstable_by(|a, b| b.cmp(a));
    largest.truncate(4);
    let windows: Vec<String> = down
        .iter()
        .map(|(port, from, to)| {
            format!(
                "{port}: {:?}..{:?}",
                from.duration_since(started),
                to.duration_since(started)
            )
        })
        .collect();
    let slow: Vec<String> = pauses
        .iter()
        .map(|pause| slow_writes_during(&observed, started, *pause))
        .collect();
    let leadership: Vec<String> = observed
        .leadership
        .iter()
        .map(|seen| {
            format!(
                "{} at {:?} (previous answer {:?}) sees leader {:?} term {}",
                seen.port,
                seen.at.duration_since(started),
                seen.before.saturating_duration_since(started),
                seen.leader,
                seen.term
            )
        })
        .collect();
    let waits: Vec<PauseWaits> = pauses
        .iter()
        .map(|pause| waits_during(&observed, ports, started, *pause))
        .collect();
    let seen = format!(
        "write pauses {pauses:?}, each with its leader and what was waited in it {waits:?}, \
         largest gaps {largest:?}; restarts {windows:?} (ports {ports:?}); \
         slow writes {slow:?}; leadership {leadership:?}"
    );
    eprintln!("{seen}");

    check_one_leader_left(ports, &seen).await;

    // The move's own pause is the one the leadership changes hands in: the
    // old-format leader gives way once a majority runs the new format, on
    // the completing member's update. The hand-over is when the new leader
    // first reported itself leading under a new identity (node and term),
    // between that answer and its previous one; the pause must overlap that
    // span. A hand-over before the update (a stalled host can cause one) is
    // not the move's.
    let (_, completing_from, completing_to) = down[1];
    let completing_from = completing_from.duration_since(started);
    let (changed_after, changed_by) =
        hand_over(&observed.leadership, started, completing_from, |node| {
            port_of(ports, node)
        })
        .unwrap_or_else(|| panic!("the leadership never changed hands: {seen}"));
    let own: Vec<&(Duration, Duration)> = pauses
        .iter()
        .filter(|(from, to)| *from <= changed_by && changed_after <= *to)
        .collect();
    assert_eq!(
        own.len(),
        1,
        "one pause holds the hand-over in {changed_after:?}..{changed_by:?}: {seen}"
    );
    let (from, to) = *own[0];
    assert!(
        from <= completing_to.duration_since(started) && to >= completing_from,
        "the hand-over pause lies on the completing member's update: {seen}"
    );
    assert!(
        to - from <= update_time + Duration::from_secs(20),
        "pause {:?} against an update of {update_time:?}",
        to - from
    );

    // And there only. A pause besides it counts as the host's only when, for
    // at least `HOST_STALLED` of it, the test's own processes waited on I/O,
    // or work outside the test kept `FOREIGN_CPU` of the host's CPUs busy. A
    // leader stopped or stuck inside the group causes neither, whatever the
    // group itself does, so such a pause is unexplained.
    let extra: Vec<&PauseWaits> = pauses
        .iter()
        .zip(&waits)
        .filter(|(pause, _)| !own.contains(pause))
        .map(|(_, waited)| waited)
        .collect();
    let outcome = if extra.is_empty() {
        Outcome::Single
    } else if extra.iter().all(|waited| waited.host_stalled()) {
        Outcome::HostStalled(seen)
    } else {
        Outcome::Unexplained(seen)
    };
    let stalled: Vec<bool> = waits.iter().map(PauseWaits::host_stalled).collect();
    Attempted {
        outcome,
        injected: injected_span.map(|span| judge_injection(&pauses, &stalled, span)),
    }
}

/// Attempts a move or a control may take while other work on the host stalls
/// the group. A shared runner under load has stalled three in a row; an
/// attempt's verdict is unchanged, only how long the host may keep spoiling
/// them.
#[cfg(target_os = "linux")]
const HOST_STALL_ATTEMPTS: usize = 6;

/// Run [`move_under_workload`] once: every check of the move's correctness
/// holds or the move fails. Write pauses besides the move's own are reported
/// with what was waited in each; they do not fail the move.
async fn move_and_report(kill_completing: bool) {
    let Attempted { outcome, .. } = move_under_workload(kill_completing, Stall::None).await;
    match outcome {
        Outcome::Single => {}
        Outcome::HostStalled(seen) => {
            eprintln!("pauses besides the move's own, the host stalled: {seen}");
        }
        Outcome::Unexplained(seen) => {
            eprintln!("pauses besides the move's own, not the host's: {seen}");
        }
    }
}

/// Three members updated one at a time under a continuous workload.
#[tokio::test(flavor = "multi_thread")]
async fn an_engine_format_move_loses_no_acknowledged_write() {
    move_and_report(false).await;
}

/// The same with the completing member killed, so its directory carries an
/// unapplied and partly uncommitted tail when it opens at the new format.
#[tokio::test(flavor = "multi_thread")]
async fn a_move_with_the_completing_member_killed_loses_no_acknowledged_write() {
    move_and_report(true).await;
}

/// The classification's negative control: the leader's process stops for
/// 800 ms while busy threads load every core of the host at the same time.
/// The busy threads are the test's own, so the host's CPUs are busy with the
/// group's work, not other work: the pause over the frozen span is
/// reported as one the host does not account for.
///
/// The frozen span's own pauses are judged, not the attempt's: an
/// unexplained pause elsewhere says nothing of the injected one. That holds
/// only while nothing else stalls the host over the span: other work that
/// keeps its disk or CPUs busy then makes the pause the host's as well, the
/// accepted masking (see [`HOST_STALLED`]), and the attempt says nothing.
/// Such an attempt is reported and the control runs again, at most
/// [`HOST_STALL_ATTEMPTS`] times; it fails when the frozen span made no
/// pause, or when the host stalled every attempt's span.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn a_stall_inside_the_group_on_a_loaded_host_is_not_retried_away() {
    const ATTEMPTS: usize = HOST_STALL_ATTEMPTS;
    for attempt in 1..=ATTEMPTS {
        let attempted =
            move_under_workload(false, Stall::LeaderOnLoadedHost(Duration::from_millis(800))).await;
        match attempted.injected.expect("the control injects a stall") {
            Injected::Unexplained => return,
            Injected::HostStalled => eprintln!(
                "control attempt {attempt}: other work stalled the host over the frozen span: {:?}",
                attempted.outcome
            ),
            Injected::NoPause => panic!(
                "control attempt {attempt}: the frozen leader made no pause: {:?}",
                attempted.outcome
            ),
        }
    }
    panic!("the host stalled the frozen span of every control attempt of {ATTEMPTS}");
}

/// Its positive control: for 3 s each Raft log sync of every member first
/// writes to the disk for a second, nothing of the group stopped. The
/// group's own processes wait on that disk through the pause it causes over
/// the stall's span, which is reported as the host's.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn a_stalled_disk_is_told_from_a_stall_inside_the_group() {
    let attempted = move_under_workload(false, Stall::StalledDisk(Duration::from_secs(3))).await;
    assert_eq!(
        attempted.injected,
        Some(Injected::HostStalled),
        "{:?}",
        attempted.outcome
    );
}

/// The injection judge's controls: the pauses over the injected span decide,
/// whatever else the attempt holds. An injected pause taken for the host's
/// beside an unexplained one elsewhere is the host's, not unexplained.
#[test]
fn only_the_pauses_over_the_injected_span_judge_it() {
    let s = Duration::from_secs;
    let pauses = [(s(2), s(3)), (s(11), s(12))];
    // The injected pause, at 2..3 s, the host's; another, unexplained.
    assert_eq!(
        judge_injection(&pauses, &[true, false], (s(2), s(3))),
        Injected::HostStalled
    );
    // The injected pause unexplained, the other the host's.
    assert_eq!(
        judge_injection(&pauses, &[false, true], (s(2), s(3))),
        Injected::Unexplained
    );
    // No pause over the span.
    assert_eq!(
        judge_injection(&pauses, &[false, false], (s(5), s(6))),
        Injected::NoPause
    );
}

/// The CPU check's controls: a host whose CPUs the group itself keeps busy
/// did not stall the group; one other work keeps busy did, and the group's
/// share is taken out of the host's busy time before comparing.
/// What a member wrote during a pause counts both processes of a member
/// restarted in it: the old one up to its last sample, the new one from its
/// start, its count starting at zero.
#[test]
fn bytes_written_in_a_pause_count_a_restarted_member_whole() {
    let t0 = Instant::now();
    let sample = |pid: u32, ms: u64, written: u64| Waited {
        port: 1,
        pid,
        at: t0 + Duration::from_millis(ms),
        ran_ns: 0,
        queued_ns: 0,
        blocked_ns: 0,
        written,
    };
    let samples = [
        sample(10, 0, 100),
        sample(10, 1_000, 150),
        sample(10, 1_500, 200),
        sample(11, 1_800, 500),
        sample(11, 2_500, 600),
    ];
    let pause = (Duration::from_millis(1_000), Duration::from_millis(2_000));
    assert_eq!(written_during(&samples, 1, t0, pause), Some(50 + 600));
    assert_eq!(
        written_during(&samples, 2, t0, pause),
        None,
        "no samples of it"
    );
}

#[test]
fn only_other_work_on_the_host_counts_as_its_stall() {
    let t0 = Instant::now();
    let sample = |ms: u64, busy_us: u64, group_us: u64| CpuTime {
        at: t0 + Duration::from_millis(ms),
        host_busy_us: busy_us,
        host_total_us: ms * 12_000,
        group_us,
    };
    let pause = (Duration::from_millis(1_000), Duration::from_millis(2_000));
    let waits = |samples: &[CpuTime]| PauseWaits {
        leader: None,
        leader_waited: None,
        group_io: Some(0.0),
        host_cpu: cpu_shares(samples, t0, pause),
        members_cores: Vec::new(),
        members_written: Vec::new(),
    };

    // Every CPU busy for the whole second, all of it the group's.
    let own = [sample(1_000, 0, 0), sample(2_000, 12_000_000, 12_000_000)];
    assert_eq!(cpu_shares(&own, t0, pause), Some((1.0, 0.0)));
    assert!(!waits(&own).host_stalled());

    // Every CPU busy, the group using two of the twelve.
    let other = [sample(1_000, 0, 0), sample(2_000, 12_000_000, 2_000_000)];
    let (busy, foreign) = cpu_shares(&other, t0, pause).unwrap();
    assert_eq!(busy, 1.0);
    assert!((foreign - 10.0 / 12.0).abs() < 1e-9);
    assert!(waits(&other).host_stalled());

    // A third of the CPUs busy with other work stays below the bound.
    let some = [sample(1_000, 0, 0), sample(2_000, 6_000_000, 2_000_000)];
    assert!(!waits(&some).host_stalled());

    // No sample after the pause: nothing to say.
    assert_eq!(cpu_shares(&own[..1], t0, pause), None);
}

/// The loss check's negative control: of the two acknowledged attempts at
/// one number, the one held covers nothing for the other.
#[test]
fn an_acknowledged_attempt_is_not_covered_by_another_at_its_number() {
    let acked = BTreeSet::from([(7, 1001), (7, 1002), (8, 1001)]);
    let held = BTreeSet::from([(7, 1002), (8, 1001), (8, 1003)]);
    assert_eq!(lost_attempts(&acked, &held), [(7, 1001)]);
}

/// The resumption check's negative control: an attempt begun before the
/// boundary does not tell that the group writes after it, however late its
/// answer comes; one begun after it does, and the late answer of an earlier
/// one takes nothing back.
#[test]
fn a_late_answer_to_an_earlier_write_is_not_a_resumption() {
    let mut observed = Observed::default();
    let before = Instant::now();
    let since = before + Duration::from_secs(1);
    let answered = since + Duration::from_secs(1);
    assert!(!observed.wrote_since(since), "nothing was written");

    observed.acknowledged((1, 1001), before, answered);
    assert!(!observed.wrote_since(since), "begun before the boundary");

    let after = since + Duration::from_millis(1);
    observed.acknowledged((2, 1002), after, answered);
    assert!(observed.wrote_since(since), "begun after it");

    observed.acknowledged((1, 1003), before, answered);
    assert!(observed.wrote_since(since));
    let attempts: Vec<Attempt> = observed.acked.iter().map(|(attempt, _)| *attempt).collect();
    assert_eq!(attempts, [(1, 1001), (2, 1002), (1, 1003)], "all are kept");
}

/// The leader check's negative control: members that name no leader, name it
/// in another term, name another, or do not answer have not settled on one.
#[test]
fn members_that_differ_on_the_leader_have_not_settled() {
    let view = |leader: &str, term: u64| Some((leader.to_string(), term));
    assert!(one_leader(&[view("2", 2), view("2", 2), view("2", 2)]));
    for unsettled in [
        [view("", 2), view("", 2), view("1", 2)],
        [view("", 2), view("", 2), view("", 2)],
        [view("2", 2), view("2", 2), view("2", 1)],
        [view("2", 2), view("3", 2), view("2", 2)],
        [view("2", 2), view("2", 2), None],
        [None, view("2", 2), view("2", 2)],
    ] {
        assert!(!one_leader(&unsettled), "{unsettled:?}");
    }
}

/// The read check's negative control: a request begun once the member
/// serves again may not be refused, though it ends soon after the downtime;
/// one under way while it was down may.
#[test]
fn a_read_begun_after_the_member_serves_again_may_not_be_refused() {
    let t0 = Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let down = [(1001u16, at(1_000), at(2_000))];
    assert!(refusal_allowed(&down, 1001, at(1_900), at(2_100)));
    assert!(refusal_allowed(&down, 1001, at(500), at(1_100)));
    assert!(!refusal_allowed(&down, 1001, at(2_050), at(2_100)));
    assert!(!refusal_allowed(&down, 1001, at(500), at(900)));
    assert!(!refusal_allowed(&down, 1002, at(1_500), at(1_600)));
}

/// The hand-over check's controls: a new leader node keeping the term is a
/// hand-over; a member that still reports the old identity, or reports the
/// new leader late, does not move the span; the span is the new leader's
/// own, from its previous answer to the one naming itself.
#[test]
fn a_hand_over_is_the_new_leaders_own_change_of_identity() {
    let t0 = Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let seen = |port: u16, before: u64, now: u64, leader: &str, term: u64| Seen {
        port,
        before: at(before),
        at: at(now),
        leader: leader.to_string(),
        term,
    };
    let port_of = |node: &str| match node {
        "1" => Some(1001),
        "2" => Some(1002),
        "3" => Some(1003),
        _ => None,
    };
    let ms = Duration::from_millis;
    // Node 2 takes over in term 1, the old leader's term.
    let same_term = [
        seen(1001, 0, 0, "1", 1),
        seen(1002, 0, 0, "1", 1),
        seen(1003, 4_000, 6_000, "2", 1),
        seen(1002, 5_000, 5_200, "2", 1),
    ];
    assert_eq!(
        hand_over(&same_term, t0, ms(3_000), port_of),
        Some((ms(5_000), ms(5_200)))
    );
    // Before the hand-over looked for, a change does not count.
    assert_eq!(hand_over(&same_term, t0, ms(5_500), port_of), None);
    // A new leader that answers late: its span is wide, and still its own.
    let late = [seen(1001, 0, 0, "1", 1), seen(1002, 2_000, 9_000, "2", 2)];
    assert_eq!(
        hand_over(&late, t0, ms(1_000), port_of),
        Some((ms(2_000), ms(9_000)))
    );
}

/// Take the reachable members 1 and 2 of a group from format bump `from` to
/// `to`, member 2 first.
async fn move_two(
    m1: CoordinodeProcess,
    m2: CoordinodeProcess,
    ports: [u16; 3],
    to: &str,
) -> (CoordinodeProcess, CoordinodeProcess) {
    let m2 = m2
        .restart_member(2, &peers_of(ports, 1), &at(to), false)
        .await;
    let m1 = m1
        .restart_member(1, &peers_of(ports, 0), &at(to), false)
        .await;
    (m1, m2)
}

/// Write `seq` on whichever of `ports` leads, within 40 s.
async fn write_on_leader(ports: &[u16], seq: i64) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        for port in ports {
            if write_seq(*port, seq).await.is_ok() {
                return;
            }
        }
        assert!(Instant::now() < deadline, "no member took write {seq}");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

async fn wait_holds(port: u16, seqs: &BTreeSet<i64>) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        if local_seqs(port)
            .await
            .is_ok_and(|held| seqs.is_subset(&held))
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "member on {port} never caught up"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// A member away through two moves of its group comes back two formats
/// behind: refused by name, it rejoins through the intermediate format
/// (read-only and behind there, matched and caught up at the group's).
#[tokio::test(flavor = "multi_thread")]
async fn a_member_two_formats_behind_rejoins_through_the_intermediate_format() {
    let ([m1, m2, m3], ports) = group_of_three().await;
    let base = engine_of(&m1);
    write_on_leader(&ports[..2], 1).await;
    let away = m3.stop_keeping_data().await;

    let (m1, m2) = move_two(m1, m2, ports, "1").await;
    write_on_leader(&ports[..2], 2).await;
    let (m1, m2) = move_two(m1, m2, ports, "2").await;
    write_on_leader(&ports[..2], 3).await;

    let (status, printed) = start_cluster_member_expecting_refusal_with_env(
        3,
        ports[2],
        &peers_of(ports, 2),
        away.path(),
        &at("2"),
    )
    .await;
    assert!(!status.success(), "two formats behind refuses: {printed}");
    assert!(
        printed.contains(&format!("engine format {base}")),
        "the refusal names the directory's format: {printed}"
    );

    let m3 = CoordinodeProcess::start_cluster_member_over(
        3,
        ports[2],
        &peers_of(ports, 2),
        away,
        &at("1"),
    )
    .await;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let report = m3.version_report();
        if report["read_only"]["behind"].as_bool() == Some(true) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "never read-only behind: {report}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    let m3 = m3
        .restart_member(3, &peers_of(ports, 2), &at("2"), false)
        .await;
    wait_holds(ports[2], &BTreeSet::from([1, 2, 3])).await;
    let report = m3.version_report();
    assert_eq!(engine_of(&m3), base + 2);
    assert!(report["read_only"].is_null(), "{report}");
    drop((m1, m2));
}

/// The other way back for a member two formats behind: removed while away,
/// the removal committed first, its directory discarded after, and added
/// again empty at the group's format.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_two_formats_behind_is_removed_and_re_added_empty() {
    use coordinode_integration::proto::admin::DecommissionNodeRequest;

    let ([m1, m2, m3], ports) = group_of_three().await;
    write_on_leader(&ports[..2], 1).await;
    let away = m3.stop_keeping_data().await;
    let (m1, m2) = move_two(m1, m2, ports, "1").await;
    let (m1, m2) = move_two(m1, m2, ports, "2").await;
    write_on_leader(&ports[..2], 2).await;

    // Removed through whichever member leads, then the directory goes.
    let deadline = Instant::now() + Duration::from_secs(40);
    let leader = loop {
        let mut removed = None;
        for member in [&m1, &m2] {
            let decommission = member
                .cluster_client()
                .await
                .decommission_node(DecommissionNodeRequest {
                    node_id: 3,
                    pruning: false,
                    force: false,
                    skip_confirmation: false,
                })
                .await;
            if decommission.is_ok() {
                removed = Some(member);
                break;
            }
        }
        if let Some(member) = removed {
            break member;
        }
        assert!(Instant::now() < deadline, "the removal never committed");
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    let mut admin = leader.cluster_client().await;
    wait_for_voters(&mut admin, 2).await;
    drop(away);

    // A member that left comes back under a new identity: the one it had
    // is retired. The harness ties a member's identity to its port.
    let returning = free_port();
    let m3 = CoordinodeProcess::start_cluster_member_with_env(
        3,
        returning,
        &peers_of(ports, 2),
        &at("2"),
    )
    .await;
    admin
        .join_node(JoinNodeRequest {
            node_id: 3,
            address: m3.member_addr(),
            pre_seeded: false,
            node_identity: m3.member_identity(),
        })
        .await
        .expect("join 3 again");
    wait_for_voters(&mut admin, 3).await;
    wait_holds(returning, &BTreeSet::from([1, 2])).await;
    assert!(m3.version_report()["read_only"].is_null());
    drop((m1, m2));
}

/// A directory two engine formats behind is refused by name and left as it
/// was; taken through the intermediate format it opens, holding its data.
/// A single-member group is the case where that is the only way.
#[tokio::test(flavor = "multi_thread")]
async fn a_directory_two_formats_behind_goes_through_the_intermediate_one() {
    let (p1, p2) = (free_port(), free_port());
    let m1 = CoordinodeProcess::start_cluster_member_with_env(1, p1, &[p2], &at("0")).await;
    m1.wait_for_leader(Duration::from_secs(20)).await;
    let base = engine_of(&m1);
    write_seq(p1, 1).await.expect("the single member writes");
    let dir = m1.stop_keeping_data().await;

    let (status, printed) =
        start_cluster_member_expecting_refusal_with_env(1, p1, &[p2], dir.path(), &at("2")).await;
    assert!(!status.success(), "two formats ahead refuses: {printed}");
    assert!(
        printed.contains(&format!("engine format {base}"))
            && printed.contains(&format!("opens only engine format {}", base + 2)),
        "the refusal names both formats: {printed}"
    );

    let m1 = CoordinodeProcess::start_cluster_member_over(1, p1, &[p2], dir, &at("1")).await;
    m1.wait_for_leader(Duration::from_secs(20)).await;
    assert_eq!(engine_of(&m1), base + 1);
    let dir = m1.stop_keeping_data().await;
    let m1 = CoordinodeProcess::start_cluster_member_over(1, p1, &[p2], dir, &at("2")).await;
    m1.wait_for_leader(Duration::from_secs(20)).await;
    assert_eq!(engine_of(&m1), base + 2);
    assert_eq!(
        local_seqs(p1).await.expect("it answers"),
        BTreeSet::from([1]),
        "the data came through both migrations"
    );
    write_seq(p1, 2)
        .await
        .expect("and the member writes at the new format");
}
