//! Kill fuzzing: a writer process killed from outside at random moments.
//!
//! The parent starts a child that writes on one thread while another runs
//! upkeep at random, and kills it with SIGKILL after a random delay: inside
//! the open, inside a write, inside a flush, a cleanup, a rebuild, a
//! compaction, wherever it lands. The child is told nothing of the kill and
//! neither side waits for any of its work to end first. Then the parent opens
//! the directory itself and reads it, before anything is verified or repaired
//! by hand. The next child continues on the same directory, so the cuts
//! accumulate.
//!
//! What the store must hold is known to the parent alone, from the
//! acknowledgements it received: every acknowledged statement is there once
//! and whole, the one statement the kill left unanswered is there whole or
//! not at all, and what one open found never changes at the next. Each
//! statement creates a node and increments a counter, so an entry replayed
//! twice shows as a counter ahead of its nodes.
//!
//! Two campaigns differ in the upkeep: one takes checkpoints and rebuilds a
//! partition from them; the other never takes one, and its journal is rotated
//! and cleaned up all the time, so the store has nothing but its tables and
//! the journal's remainder to come back from.
//!
//! A kill ends the process, not the machine: what the process had handed to
//! the operating system stays. Power loss is the business of the crash
//! filesystem's tests.
//!
//! The test runner's settings end a campaign, its children with it, as a
//! failure at two minutes, whatever it waits for by then.
//!
//! `COORDINODE_KILL_FUZZ_SEED` replays a reported run.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::io::BufRead as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

/// No round starts later than this: half of what the test runner gives the
/// campaign, so the last round and its check have the rest.
const LAST_ROUND_STARTS: Duration = Duration::from_secs(60);
/// A seed to replay; drawn from the clock otherwise.
const SEED: &str = "COORDINODE_KILL_FUZZ_SEED";
/// Set by the parent for the child: the directory it writes.
const CHILD_DIR: &str = "COORDINODE_KILL_FUZZ_CHILD_DIR";
/// Set by the parent for the child: its first node id and its own seed.
const CHILD_FIRST_ID: &str = "COORDINODE_KILL_FUZZ_CHILD_FIRST_ID";
const CHILD_SEED: &str = "COORDINODE_KILL_FUZZ_CHILD_SEED";
/// Set by the parent for the child: the [`Upkeep`] it runs.
const CHILD_UPKEEP: &str = "COORDINODE_KILL_FUZZ_CHILD_UPKEEP";
/// Ids each child may use; children never share one.
const IDS_PER_CHILD: i64 = 1_000_000;
/// The longest a child runs before its kill.
const MAX_KILL_DELAY_MS: u64 = 1_500;
/// How long a child may take to open the store and acknowledge a write.
const FIRST_ACK_WAIT: Duration = Duration::from_secs(30);

/// What a child does beside its writes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Upkeep {
    /// Flush, checkpoint, rebuild the nodes from the latest checkpoint,
    /// compact.
    Checkpoints,
    /// Clean up a journal of small segments kept for a second, compact.
    /// Never a checkpoint.
    JournalOnly,
}

impl Upkeep {
    fn name(self) -> &'static str {
        match self {
            Self::Checkpoints => "checkpoints",
            Self::JournalOnly => "journal-only",
        }
    }

    fn named(name: &str) -> Self {
        [Self::Checkpoints, Self::JournalOnly]
            .into_iter()
            .find(|upkeep| upkeep.name() == name)
            .expect("the upkeep of a child")
    }

    fn open(self, dir: &Path) -> Database {
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        if self == Self::JournalOnly {
            config.oplog_segment_max_entries = 16;
            config.oplog_retention_secs = 1;
        }
        Database::open_with_config(config).expect("open in the child")
    }
}

/// What a child reports on its standard output, a line each.
#[derive(Debug, Clone, Copy)]
enum Report {
    /// The statement of this node was acknowledged.
    Acknowledged(i64),
    /// A cleanup removed segments of the journal.
    Purged,
}

impl Report {
    fn parse(line: &str) -> Option<Self> {
        if line == "purged" {
            return Some(Self::Purged);
        }
        let id = line.strip_prefix("ack ")?;
        Some(Self::Acknowledged(id.parse().expect("ack id")))
    }
}

/// xorshift64: a seeded sequence for the kill delays and maintenance steps.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|v| v.parse().expect(name))
}

/// The text node `id` is written with.
fn body(id: i64) -> String {
    format!("word{} of {id}", id % 13)
}

/// Child half: write and maintain until killed. Run on its own it has no
/// directory and returns.
#[test]
fn kill_fuzz_child() {
    let Some(dir) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    // Ends the line the test runner began, so the first report is a line.
    println!();
    let first_id = env_u64(CHILD_FIRST_ID).expect("first id") as i64;
    let mut rng = Rng::new(env_u64(CHILD_SEED).expect("child seed"));
    let upkeep = Upkeep::named(&std::env::var(CHILD_UPKEEP).expect("upkeep"));
    let db = Arc::new(upkeep.open(Path::new(&dir)));
    // A rebuild replays the journal it read; writes landing meanwhile would
    // be uncovered entries it refuses for, so writes pause around it.
    let gate = Arc::new(parking_lot::RwLock::new(()));

    let writer = {
        let db = Arc::clone(&db);
        let gate = Arc::clone(&gate);
        std::thread::spawn(move || {
            for id in first_id..first_id + IDS_PER_CHILD {
                let _held = gate.read();
                let x = (id % 97) as f64 / 97.0;
                db.execute_cypher_shared(
                    &format!(
                        "MATCH (t:Tally) \
                         CREATE (:K {{id: {id}, vec: [{x}, 1.0, 0.5], body: '{}'}}) \
                         SET doc_inc(t.data.n, 1)",
                        body(id)
                    ),
                    None,
                    None,
                    None,
                    None,
                )
                .expect("write in the child");
                println!("ack {id}");
            }
        })
    };

    let mut checkpoint = None;
    loop {
        std::thread::sleep(Duration::from_millis(rng.below(50)));
        match (upkeep, rng.below(4)) {
            (Upkeep::Checkpoints, 0) => db.persist().expect("persist"),
            (Upkeep::Checkpoints, 1) => checkpoint = Some(db.checkpoint(2).expect("checkpoint")),
            (Upkeep::Checkpoints, 2) => {
                if let Some(ckpt) = &checkpoint {
                    let _paused = gate.write();
                    rebuild_nodes(db.engine(), ckpt);
                }
            }
            (Upkeep::JournalOnly, 0..=2) => {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("clock")
                    .as_secs();
                let removed = db
                    .engine()
                    .oplog_purge_expired(now, u64::MAX)
                    .expect("clean up the journal");
                if removed > 0 {
                    println!("purged");
                }
            }
            _ => db.engine().major_compact(Partition::Node).expect("compact"),
        }
        assert!(!writer.is_finished(), "the writer stopped");
    }
}

/// Rebuild the node partition from `ckpt` and the journal after it, as a
/// repair of that partition does.
fn rebuild_nodes(engine: &StorageEngine, ckpt: &Path) {
    let floor = engine.checkpoint_replay_floor(ckpt).expect("replay floor");
    let since = engine
        .oplog_read_since(floor)
        .expect("read the journal")
        .expect("a journal");
    engine
        .repair_partition_from_checkpoint(ckpt, &since, Partition::Node)
        .expect("rebuild");
}

/// Every file under `dir` with its length, for a failure report.
fn listing(dir: &Path) -> String {
    let mut out = String::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            match entry.metadata() {
                Ok(m) if m.is_dir() => stack.push(path),
                Ok(m) => out.push_str(&format!(
                    "{:>12} {}\n",
                    m.len(),
                    path.strip_prefix(dir).unwrap_or(&path).display()
                )),
                Err(e) => out.push_str(&format!("{:>12} {} ({e})\n", "?", path.display())),
            }
        }
    }
    out
}

fn int(row: &BTreeMap<String, Value>, column: &str) -> Result<i64, String> {
    match row.get(column) {
        Some(Value::Int(i)) => Ok(*i),
        // An increment may leave the counter a float; it counts whole steps.
        Some(Value::Float(f)) if f.fract() == 0.0 => Ok(*f as i64),
        other => Err(format!("{column} is {other:?}")),
    }
}

/// Open `dir` after a kill and check it holds exactly the nodes of `kept`,
/// each once and whole, with or without `unanswered`, which joins `kept` when
/// it is there. Nothing is repaired by hand: the database is returned as the
/// open left it.
fn check(
    dir: &Path,
    kept: &mut BTreeMap<i64, String>,
    unanswered: i64,
) -> Result<Database, String> {
    let mut db = Database::open(dir).map_err(|e| format!("open: {e}"))?;
    let rows = db
        .execute_cypher("MATCH (k:K) RETURN k.id AS id, k.body AS body")
        .map_err(|e| format!("scan: {e}"))?;
    let mut found = BTreeMap::new();
    for row in &rows {
        let id = int(row, "id")?;
        let Some(Value::String(body)) = row.get("body") else {
            return Err(format!("node {id} lost its body: {row:?}"));
        };
        if found.insert(id, body.clone()).is_some() {
            return Err(format!("node {id} is there twice"));
        }
    }
    if found.contains_key(&unanswered) {
        kept.insert(unanswered, body(unanswered));
    }
    if found != *kept {
        let first = |ids: &mut dyn Iterator<Item = &i64>| ids.take(20).copied().collect::<Vec<_>>();
        return Err(format!(
            "{} nodes kept, {} found; lost: {:?}; never acknowledged or gone before: {:?}; \
             changed: {:?} (first 20 of each)",
            kept.len(),
            found.len(),
            first(&mut kept.keys().filter(|id| !found.contains_key(id))),
            first(&mut found.keys().filter(|id| !kept.contains_key(id))),
            first(
                &mut kept
                    .iter()
                    .filter(|(id, body)| found.get(id).is_some_and(|f| f != *body))
                    .map(|(id, _)| id)
            ),
        ));
    }
    let tally = db
        .execute_cypher("MATCH (t:Tally) RETURN t.data.n AS n")
        .map_err(|e| format!("tally: {e}"))?;
    let [tally] = tally.as_slice() else {
        return Err(format!("{} tallies", tally.len()));
    };
    if int(tally, "n")? != kept.len() as i64 {
        return Err(format!(
            "the tally counts {:?} statements, {} nodes are there",
            tally.get("n"),
            kept.len()
        ));
    }
    // The newest and the oldest node through the index.
    for id in [kept.keys().next(), kept.keys().next_back()]
        .into_iter()
        .flatten()
    {
        let rows = db
            .execute_cypher(&format!("MATCH (k:K {{id: {id}}}) RETURN k.id AS id"))
            .map_err(|e| format!("indexed lookup: {e}"))?;
        let [row] = rows.as_slice() else {
            return Err(format!("indexed lookup of {id} found {} nodes", rows.len()));
        };
        if int(row, "id")? != *id {
            return Err(format!("indexed lookup of {id} answered {row:?}"));
        }
    }
    let pending = db.engine().pending_rebuilds().map_err(|e| format!("{e}"))?;
    if !pending.is_empty() {
        return Err(format!("rebuilds left pending: {pending:?}"));
    }
    Ok(db)
}

/// Verify every table of `db`, repairing what is damaged: after kills alone
/// nothing is.
fn scrub(db: &mut Database) -> Result<(), String> {
    let report = db.verify_and_repair().map_err(|e| format!("scrub: {e}"))?;
    if !report.is_clean() {
        return Err(format!("scrub not clean: {report:?}"));
    }
    Ok(())
}

/// Collect the reports of a child until its first acknowledgement, into
/// `reports`. An `Err` says why there will be none.
fn first_ack(from: &Receiver<Report>, reports: &mut Vec<Report>) -> Result<(), &'static str> {
    let deadline = Instant::now() + FIRST_ACK_WAIT;
    loop {
        match from.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(report) => {
                reports.push(report);
                if matches!(report, Report::Acknowledged(_)) {
                    return Ok(());
                }
            }
            Err(RecvTimeoutError::Timeout) => return Err("no write acknowledged in time"),
            Err(RecvTimeoutError::Disconnected) => return Err("the child ended by itself"),
        }
    }
}

/// Kill children running `upkeep` over one directory until
/// [`LAST_ROUND_STARTS`], checking the store after each.
fn campaign(upkeep: Upkeep) {
    let seed = env_u64(SEED).unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos() as u64
    });
    let started = Instant::now();
    eprintln!("kill fuzz, {upkeep:?}: seed {seed}");
    let mut rng = Rng::new(seed);
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("first open");
        db.execute_cypher("CREATE INDEX k_id ON :K(id)")
            .expect("b-tree index");
        db.execute_cypher(r#"CREATE VECTOR INDEX k_vec ON :K(vec) OPTIONS {metric: "l2"}"#)
            .expect("vector index");
        db.execute_cypher("CREATE TEXT INDEX k_body ON :K(body)")
            .expect("text index");
        db.execute_cypher("CREATE (:Tally {data: {n: 0}})")
            .expect("tally");
    }

    let mut kept = BTreeMap::new();
    let (mut round, mut under_load, mut acknowledged, mut purges) = (0i64, 0, 0usize, 0usize);
    while started.elapsed() < LAST_ROUND_STARTS {
        round += 1;
        let first_id = round * IDS_PER_CHILD;
        // One kill in four falls at any time from the start of the process,
        // its open included; the others at any time from its first write on.
        let from_the_start = rng.below(4) == 0;
        let delay = Duration::from_millis(rng.below(MAX_KILL_DELAY_MS));
        let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "integration::kill_fuzz::kill_fuzz_child",
                "--nocapture",
            ])
            .env(CHILD_DIR, dir.path())
            .env(CHILD_FIRST_ID, first_id.to_string())
            .env(CHILD_SEED, rng.next().to_string())
            .env(CHILD_UPKEEP, upkeep.name())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("start the child");
        let stdout = child.stdout.take().expect("child stdout");
        let stderr = child.stderr.take().expect("child stderr");
        let (to, from) = channel();
        let reader = std::thread::spawn(move || {
            std::io::BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
                .filter_map(|line| Report::parse(&line))
                // The parent takes every report until this end is dropped.
                .for_each(|report| to.send(report).expect("the parent reads"));
        });
        // Read as it comes: a full pipe would stop the child.
        let stderr =
            std::thread::spawn(move || std::io::read_to_string(stderr).expect("child stderr"));

        let mut reports = Vec::new();
        let ready = if from_the_start {
            Ok(())
        } else {
            first_ack(&from, &mut reports)
        };
        std::thread::sleep(delay);
        let early = child.try_wait().expect("poll the child");
        let killed = child.kill();
        let status = child.wait().expect("reap the child");
        reports.extend(from.iter());
        reader.join().expect("read the reports");
        let stderr = stderr.join().expect("read the errors");

        let fail = |what: String| -> ! {
            panic!(
                "kill fuzz, {upkeep:?}, seed {seed}, round {round}, kill {delay:?} after {}: \
                 {what}\nchild: {status:?}\n--- child stderr ---\n{stderr}\n--- files ---\n{}",
                if from_the_start {
                    "the start"
                } else {
                    "the first write"
                },
                listing(dir.path())
            )
        };
        if let Err(why) = ready {
            fail(why.to_owned());
        }
        if let Some(exited) = early {
            fail(format!("the child ended before its kill: {exited:?}"));
        }
        if let Err(e) = killed {
            fail(format!("the kill was not sent: {e}"));
        }
        if !coordinode_test_fixtures::ended_by_kill(status) {
            fail("the child did not end by the kill".to_owned());
        }

        let mut unanswered = first_id;
        for report in &reports {
            match *report {
                Report::Acknowledged(id) => {
                    if id != unanswered {
                        fail(format!("acknowledged {id} before {unanswered}"));
                    }
                    kept.insert(id, body(id));
                    acknowledged += 1;
                    unanswered = id + 1;
                }
                Report::Purged => purges += 1,
            }
        }
        under_load += usize::from(unanswered > first_id);
        let checked = check(dir.path(), &mut kept, unanswered);
        let checked = checked.and_then(|mut db| match upkeep {
            Upkeep::Checkpoints => scrub(&mut db),
            // The next kill falls on what the opens alone made of this one.
            Upkeep::JournalOnly => Ok(()),
        });
        if let Err(e) = checked {
            fail(e);
        }
        if upkeep == Upkeep::JournalOnly && dir.path().join("checkpoints").exists() {
            fail("a checkpoint was taken".to_owned());
        }
    }
    if upkeep == Upkeep::JournalOnly {
        let mut db = Database::open(dir.path()).expect("last open");
        scrub(&mut db).unwrap_or_else(|e| panic!("kill fuzz, {upkeep:?}, seed {seed}: {e}"));
    }
    eprintln!(
        "kill fuzz, {upkeep:?}: seed {seed}, {round} kills, {under_load} of them under load, \
         {acknowledged} acknowledged statements, {purges} cleanups that removed segments, {:?}",
        started.elapsed()
    );
    // The second is what checks the first one's writes across another kill.
    assert!(
        under_load >= 2,
        "seed {seed}: {under_load} kills fell on a running load, two are the least"
    );
    assert!(
        upkeep == Upkeep::Checkpoints || purges > 0,
        "seed {seed}: the journal was never cleaned up"
    );
}

/// A writer killed at random moments loses no acknowledged write, and its
/// directory opens clean every time.
#[test]
fn a_writer_killed_at_random_moments_loses_nothing() {
    campaign(Upkeep::Checkpoints);
}

/// The same without a checkpoint ever taken, over a journal whose beginning
/// is cleaned up while the writer runs.
#[test]
fn a_writer_killed_with_no_checkpoint_and_a_purged_journal_loses_nothing() {
    campaign(Upkeep::JournalOnly);
}
