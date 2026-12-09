//! `bench-vector-dataset`: synthetic dataset for the high-dimension tiers.
//!
//! Draws `n_train` base and `n_test` query vectors from N(0, 1) on the
//! requested dimension, L2-normalises them (the distribution an angular
//! embedding model emits), and computes the exact cosine top-k of every
//! query with the engine's exact evaluation and order. Writes the triplet
//! `<prefix>_{base,query}.fvecs` + `<prefix>_groundtruth.ivecs` the bench
//! bins read. A triplet already in place is left alone.
//!
//! The generator is SplitMix64 with a Box-Muller transform, written out
//! here so that one seed yields the same dataset on every host and every
//! build, independent of a random-number crate's version.

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used)]

#[allow(dead_code)]
mod fvecs;
#[allow(dead_code)]
mod gt;

use std::path::PathBuf;

use clap::Parser;
use coordinode_core::graph::types::VectorMetric;
use tracing::info;

#[derive(Parser, Debug)]
#[command(name = "bench-vector-dataset", version)]
struct Args {
    /// Vector dimension.
    #[arg(long)]
    d: usize,

    /// Number of base vectors.
    #[arg(long, default_value_t = 100_000)]
    n_train: usize,

    /// Number of query vectors.
    #[arg(long, default_value_t = 1_000)]
    n_test: usize,

    /// Neighbours per query in the groundtruth.
    #[arg(long, default_value_t = 100)]
    k: usize,

    /// Generator seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Output directory.
    #[arg(long)]
    output: PathBuf,

    /// File name prefix of the triplet.
    #[arg(long)]
    prefix: String,
}

/// SplitMix64: a full-period 64-bit generator, its output a fixed function
/// of the seed.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on (0, 1]: the top 53 bits, shifted off zero so the
    /// logarithm below is finite.
    fn next_open_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    /// Two independent N(0, 1) samples (Box-Muller).
    fn next_normal_pair(&mut self) -> (f64, f64) {
        let r = (-2.0 * self.next_open_unit().ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * self.next_open_unit();
        (r * theta.cos(), r * theta.sin())
    }
}

/// `n` rows of `d` N(0, 1) values, each row scaled to unit L2 norm.
fn unit_rows(rng: &mut SplitMix64, n: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * d);
    let mut row = vec![0f64; d];
    for _ in 0..n {
        let mut i = 0;
        while i < d {
            let (a, b) = rng.next_normal_pair();
            row[i] = a;
            if i + 1 < d {
                row[i + 1] = b;
            }
            i += 2;
        }
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-8);
        out.extend(row.iter().map(|x| (x / norm) as f32));
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();
    if args.d == 0 || args.n_train == 0 || args.n_test == 0 || args.k == 0 {
        return Err("--d, --n-train, --n-test and --k must be positive".into());
    }
    if args.k > args.n_train {
        return Err(format!("--k {} exceeds --n-train {}", args.k, args.n_train).into());
    }

    std::fs::create_dir_all(&args.output)?;
    let base = args.output.join(format!("{}_base.fvecs", args.prefix));
    let query = args.output.join(format!("{}_query.fvecs", args.prefix));
    let truth = args
        .output
        .join(format!("{}_groundtruth.ivecs", args.prefix));
    if base.is_file() && query.is_file() && truth.is_file() {
        info!(dir = ?args.output, "triplet already present, skipped");
        return Ok(());
    }

    let mut rng = SplitMix64(args.seed);
    info!(n = args.n_train, d = args.d, "sampling base vectors");
    let train = unit_rows(&mut rng, args.n_train, args.d);
    info!(n = args.n_test, d = args.d, "sampling query vectors");
    let queries = unit_rows(&mut rng, args.n_test, args.d);

    info!(k = args.k, "computing the exact top-k of every query");
    let neighbours = gt::brute_force_gt(&train, &queries, args.d, args.k, VectorMetric::Cosine)?;

    fvecs::write_fvecs(&base, args.d, &train)?;
    fvecs::write_fvecs(&query, args.d, &queries)?;
    fvecs::write_ivecs(&truth, args.k, &neighbours)?;
    info!(?base, ?query, ?truth, "dataset written");
    Ok(())
}

#[cfg(test)]
#[path = "dataset_main/tests.rs"]
mod tests;
