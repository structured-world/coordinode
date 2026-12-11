//! Diagnostic builds only (`stage-timing`): how long each stage of a
//! statement's way through the server takes, recorded as
//! `coordinode_stage_duration_seconds{stage}` so a benchmark run can tell
//! where the time between a request and its answer goes. The crates on that
//! way call [`record`] under their own `stage-timing` feature, which turns
//! this one on; a shipped build compiles none of it.

// no-std: caller-provided clock trait.
use std::time::Instant;

/// Record that `stage` took the time since `since`.
pub fn record(stage: &'static str, since: Instant) {
    // Taken first: the receiver of `.record` is evaluated before its
    // argument, so the series lookup would otherwise count as the stage.
    let elapsed = since.elapsed().as_secs_f64();
    metrics::histogram!("coordinode_stage_duration_seconds", "stage" => stage).record(elapsed);
}

/// The way of one slow write through a member, by consensus log index: each
/// stage marks the index as it passes, and the writer's answer prints the
/// marks of a write that took longer than `COORDINODE_SLOW_WRITE_MS`
/// (25 by default) as one line on stderr, in milliseconds since the write
/// was handed to consensus.
pub mod trace {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// Marks kept at most; a member that only follows never answers a
    /// writer, so its marks are dropped oldest first.
    const KEPT: usize = 8192;

    type Marks = BTreeMap<u64, Vec<(&'static str, u64, Instant)>>;

    fn marks() -> &'static Mutex<Marks> {
        static MARKS: OnceLock<Mutex<Marks>> = OnceLock::new();
        MARKS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn threshold() -> Duration {
        static THRESHOLD: OnceLock<Duration> = OnceLock::new();
        *THRESHOLD.get_or_init(|| {
            let ms = std::env::var("COORDINODE_SLOW_WRITE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(25);
            Duration::from_millis(ms)
        })
    }

    /// Entry `index` passed `stage` now; `peer` names the other member for
    /// a stage that has one, and is zero otherwise.
    pub fn mark(index: u64, stage: &'static str, peer: u64) {
        range(index, index, stage, peer);
    }

    /// Entries `first..=last` passed `stage` now.
    pub fn range(first: u64, last: u64, stage: &'static str, peer: u64) {
        let now = Instant::now();
        let Ok(mut marks) = marks().lock() else {
            return;
        };
        for index in first..=last {
            marks.entry(index).or_default().push((stage, peer, now));
        }
        while marks.len() > KEPT {
            marks.pop_first();
        }
    }

    /// `peer` answered for every entry up to `through`: marked on each
    /// entry sent to it that has no answer from it yet.
    pub fn answered_through(through: u64, peer: u64) {
        let now = Instant::now();
        let Ok(mut marks) = marks().lock() else {
            return;
        };
        for (_, entry) in marks.range_mut(..=through) {
            let sent = entry.iter().any(|&(s, p, _)| s == "sent" && p == peer);
            let acked = entry.iter().any(|&(s, p, _)| s == "acked" && p == peer);
            if sent && !acked {
                entry.push(("acked", peer, now));
            }
        }
    }

    /// The writer of entry `index`, handed to consensus at `since`, is
    /// answered now: its marks are printed if it was slow, and dropped.
    pub fn finish(index: u64, since: Instant) {
        let taken = marks().lock().ok().and_then(|mut m| m.remove(&index));
        let total = since.elapsed();
        if total < threshold() {
            return;
        }
        let ms = |at: Instant| at.saturating_duration_since(since).as_secs_f64() * 1e3;
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let mut line = format!(
            "slow-write index={index} wall={wall:.6} total_ms={:.3}",
            total.as_secs_f64() * 1e3
        );
        for (stage, peer, at) in taken.unwrap_or_default() {
            if peer == 0 {
                line.push_str(&format!(" {stage}={:.3}", ms(at)));
            } else {
                line.push_str(&format!(" {stage}@{peer}={:.3}", ms(at)));
            }
        }
        eprintln!("{line}");
    }
}

/// Record that `stage`, called from `caller`, took the time since `since`:
/// the same stage told apart by where it is called from.
pub fn record_from(stage: &'static str, caller: &std::panic::Location<'_>, since: Instant) {
    // Taken before the label is formatted and the series looked up.
    let elapsed = since.elapsed().as_secs_f64();
    let caller = format!("{}:{}", caller.file(), caller.line());
    metrics::histogram!(
        "coordinode_stage_duration_seconds",
        "stage" => stage,
        "caller" => caller
    )
    .record(elapsed);
}
