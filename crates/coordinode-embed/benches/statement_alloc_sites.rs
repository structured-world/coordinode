//! Where the allocations of the `statement_cost` point read come from, as a
//! server runs it (the shared path): each allocation made while the reads
//! run is attributed to the nearest frames of this workspace's crates on
//! its stack, and the sites are printed by count per read. Capturing a
//! stack per allocation is slow, so this binary reports no times and runs a
//! few hundred reads. Build it with symbols:
//! `cargo bench -p coordinode-embed --bench statement_alloc_sites --config
//! profile.bench.strip=false --config 'profile.bench.debug="line-tables-only"'`.
//! `STATEMENT_ALLOC_DEPTH` sets how many workspace frames name a site
//! (default 2).
#![allow(clippy::expect_used, clippy::print_stdout)]

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use coordinode_core::graph::types::Value;
use tracking_allocator::{AllocationGroupId, AllocationRegistry, AllocationTracker};

// Only the store this binary opens is used of the shared statements.
#[allow(dead_code)]
#[path = "support/statement_cost.rs"]
mod statement_cost;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

thread_local! {
    /// Whether this thread's allocations are attributed now.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    /// Whether this thread is inside the attribution itself, whose own
    /// allocations are not counted.
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

/// Allocations per site.
static SITES: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
/// Workspace frames naming a site.
static DEPTH: AtomicUsize = AtomicUsize::new(2);

/// The site of the allocation being made: the nearest frames of this
/// workspace's crates on the stack.
fn site() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    // A frame is a "N: name" line followed by an "at file:line" line; an
    // inlined frame's name carries no module path, so a frame is this
    // workspace's by its source file.
    let mut frames: Vec<String> = Vec::new();
    let mut name = "";
    for line in trace.lines().map(str::trim) {
        if let Some(file) = line.strip_prefix("at ") {
            let ours = (file.contains("/crates/coordinode-") || file.starts_with("./src/"))
                && !file.contains("/benches/");
            if ours {
                let file = file.rsplit_once("/crates/").map_or(file, |(_, f)| f);
                frames.push(format!("{name} @ {file}"));
                if frames.len() == DEPTH.load(Ordering::Relaxed) {
                    break;
                }
            }
        } else if let Some((_, frame)) = line.split_once(": ") {
            name = frame;
        }
    }
    if frames.is_empty() {
        "(outside the workspace)".to_string()
    } else {
        frames.join("  <-  ")
    }
}

struct Sites;

impl AllocationTracker for Sites {
    fn allocated(&self, _addr: usize, _size: usize, _wrapped: usize, _group: AllocationGroupId) {
        if !RECORDING.with(Cell::get) || IN_HOOK.with(Cell::get) {
            return;
        }
        IN_HOOK.with(|h| h.set(true));
        let name = site();
        if let Ok(mut sites) = SITES.lock() {
            *sites
                .get_or_insert_with(HashMap::new)
                .entry(name)
                .or_default() += 1;
        }
        IN_HOOK.with(|h| h.set(false));
    }

    fn deallocated(
        &self,
        _addr: usize,
        _size: usize,
        _wrapped: usize,
        _source: AllocationGroupId,
        _current: AllocationGroupId,
    ) {
    }
}

/// Reads attributed: enough to rank the sites, few enough to finish.
const READS: usize = 200;

fn read(db: &coordinode_embed::Database, i: usize) {
    let params = HashMap::from([("id".to_string(), Value::Int(i as i64 % 1000))]);
    db.execute_cypher_shared_with(
        "MATCH (n:User) WHERE n.id = $id RETURN n.name",
        Some(params),
        None,
        &coordinode_embed::db::StatementOptions::default(),
    )
    .expect("read");
}

fn main() {
    if let Some(depth) = std::env::var("STATEMENT_ALLOC_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        DEPTH.store(depth, Ordering::Relaxed);
    }
    AllocationRegistry::set_global_tracker(Sites).expect("the only tracker");
    AllocationRegistry::enable_tracking();
    let dir = tempfile::tempdir().expect("tempdir");
    let db = statement_cost::open(dir.path(), false);
    // Warm the plan and the storage paths, outside the attribution.
    for i in 0..1000 {
        read(&db, i);
    }
    for i in 0..READS {
        RECORDING.with(|r| r.set(true));
        read(&db, i);
        RECORDING.with(|r| r.set(false));
    }
    let sites = SITES.lock().expect("sites").take().unwrap_or_default();
    let mut ranked: Vec<(String, u64)> = sites.into_iter().collect();
    ranked.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let total: u64 = ranked.iter().map(|(_, n)| n).sum();
    println!("allocations per read: {:.1}", total as f64 / READS as f64);
    for (name, n) in ranked.iter().take(60) {
        println!("{:>7.2}  {name}", *n as f64 / READS as f64);
    }
}
