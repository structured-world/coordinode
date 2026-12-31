//! `coordinode-migrate --data <dir> [--apply | --check]`: report, or rewrite,
//! what in a stopped server's data directory an earlier build wrote in a
//! shape this build no longer reads.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: coordinode-migrate --data <dir> [--apply | --check | --journal-stats | --node-sizes]\n\n\
    Reports every store in the data directory this build's open refuses\n\
    before it writes (restore claims, engine format, tree placement, temporal\n\
    layout), changing nothing, and what an earlier build wrote in a shape\n\
    this build no longer reads and a migration knows. It does not check\n\
    everything an open reads past those checks. --apply ends without a\n\
    change when a store is\n\
    refused or nothing is left to rewrite; otherwise it rewrites, first keeping\n\
    every file of a store under <dir>/migrate-backup/<run>/, table and blob\n\
    files as hard links where the filesystem has them, the rest as copies.\n\
    --check decodes every catalog record of the store and its checkpoints and\n\
    lists the ones this build cannot read, migrated or not. --journal-stats\n\
    totals what the store's journal holds, by kind of write and key prefix.\n\
    --node-sizes totals the nodes' own records by label and property, and\n\
    apart from them the copies kept of temporal nodes; it stops at a record\n\
    it cannot decode and names it.\n\
    Stop the server first.";

enum Mode {
    Survey,
    Apply,
    Check,
    JournalStats,
    NodeSizes,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut data = None;
    let mut mode = Mode::Survey;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--data" => data = iter.next().map(PathBuf::from),
            "--apply" => mode = Mode::Apply,
            "--check" => mode = Mode::Check,
            "--journal-stats" => mode = Mode::JournalStats,
            "--node-sizes" => mode = Mode::NodeSizes,
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument {other}\n\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(data) = data else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let outcome = match mode {
        Mode::Survey => migrate(&data, false),
        Mode::Apply => migrate(&data, true),
        Mode::Check => check(&data),
        Mode::JournalStats => journal_stats(&data),
        Mode::NodeSizes => node_sizes(&data),
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn migrate(data: &Path, apply: bool) -> anyhow::Result<bool> {
    let found = if apply {
        // Each attempt its own backup directory, never one an earlier
        // attempt left.
        let since_epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
        let run = format!(
            "{}-{:09}-{}",
            since_epoch.as_secs(),
            since_epoch.subsec_nanos(),
            std::process::id()
        );
        coordinode_migrate::apply(data, &run)?
    } else {
        coordinode_migrate::survey(data)?
    };
    let mut total = 0;
    for (migration, findings) in &found {
        println!("{}: {}", migration.name, migration.summary);
        if findings.is_empty() {
            println!("  nothing found");
        }
        for finding in findings {
            println!("  {}: {}", finding.path.display(), finding.detail);
        }
        total += findings.len();
    }
    let refused = coordinode_migrate::refusals(&found).count();
    if refused > 0 {
        println!(
            "{refused} places this build does not bring forward: the directory is refused, \
             nothing was changed"
        );
        return Ok(false);
    }
    match (total, apply) {
        (0, _) => {
            println!("every store here passes this build's format checks; nothing to rewrite")
        }
        (n, false) => println!("{n} places to rewrite; run again with --apply"),
        (n, true) => println!("{n} places rewritten"),
    }
    Ok(true)
}

fn journal_stats(data: &Path) -> anyhow::Result<bool> {
    let s = coordinode_migrate::journal_stats::journal_stats(data, 25)?;
    let hours = s.span.map_or(0.0, |(lo, hi)| {
        // HLC: the wall clock in milliseconds above a 16-bit logical counter.
        ((hi >> 16).saturating_sub(lo >> 16)) as f64 / 3_600_000.0
    });
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!(
        "{} records, {} proposals over {hours:.2} h; envelopes {:.1} MiB, frames {:.1} MiB",
        s.records,
        s.proposals,
        mib(s.envelope_bytes),
        mib(s.frame_bytes)
    );
    println!("class: writes, keys MiB, values MiB, distinct keys, most writes of one key");
    for (class, c) in &s.classes {
        println!(
            "  {class}: {}, {:.1}, {:.1}, {}, {}",
            c.writes,
            mib(c.key_bytes),
            mib(c.value_bytes),
            c.distinct_keys,
            c.max_per_key
        );
    }
    println!("keys written most often:");
    for (class, key, n) in &s.hottest {
        println!("  {n} x {class} {key}");
    }
    println!("node rewrites per label: rewrites, MiB written, MiB that changed");
    for (label, r) in &s.node_rewrites {
        println!(
            "  {label}: {}, {:.1}, {:.2}",
            r.rewrites,
            mib(r.bytes),
            mib(r.changed_bytes)
        );
        for (field, changes, size) in r.fields.iter().take(8) {
            println!("    {field}: {size} bytes, changed in {changes} rewrites");
        }
    }
    Ok(true)
}

fn node_sizes(data: &Path) -> anyhow::Result<bool> {
    let kib = |b: u64| b as f64 / 1024.0;
    let mut total = 0;
    let held = coordinode_migrate::node_sizes::node_sizes(data)?;
    println!("label: records, KiB, largest KiB; properties: records, KiB");
    for (label, sizes) in held.labels {
        total += sizes.bytes;
        println!(
            "  {label}: {}, {:.1}, {:.1}",
            sizes.records,
            kib(sizes.bytes),
            kib(sizes.max_bytes)
        );
        for (name, records, bytes) in sizes.properties.iter().take(4) {
            println!("    {name}: {records}, {:.1}", kib(*bytes));
        }
    }
    println!("current node records: {:.1} KiB", kib(total));
    println!(
        "copies of temporal nodes: {}, {:.1} KiB",
        held.copies,
        kib(held.copy_bytes)
    );
    Ok(true)
}

fn check(data: &Path) -> anyhow::Result<bool> {
    let mut clean = true;
    for store in coordinode_migrate::check::check(data)? {
        println!("{}", store.path.display());
        let counts: Vec<String> = store
            .checked
            .iter()
            .map(|(what, n)| format!("{n} {what}"))
            .collect();
        println!("  checked: {}", counts.join(", "));
        for bad in &store.unreadable {
            clean = false;
            println!("  UNREADABLE {} {}: {}", bad.what, bad.key, bad.error);
            println!("    {}", bad.content);
        }
    }
    if clean {
        println!("every catalog record reads");
    }
    Ok(clean)
}
