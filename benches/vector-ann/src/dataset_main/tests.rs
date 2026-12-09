#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{SplitMix64, unit_rows};

/// One seed must give one dataset on every host and build: the published
/// synthetic tiers are reproduced from it. The first outputs of SplitMix64
/// seeded with 0 are the reference values of the algorithm.
#[test]
fn splitmix64_matches_the_reference_sequence() {
    let mut rng = SplitMix64(0);
    assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
    assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
    assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
}

/// Every row is unit length (the angular distribution), and odd dimensions
/// fill the last coordinate too.
#[test]
fn rows_are_unit_length_in_odd_dimensions() {
    let mut rng = SplitMix64(7);
    let d = 5;
    let rows = unit_rows(&mut rng, 4, d);
    assert_eq!(rows.len(), 4 * d);
    for row in rows.chunks_exact(d) {
        let norm: f64 = row.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
        assert!((norm - 1.0).abs() < 1e-5, "norm^2 {norm}");
        assert!(row.iter().all(|x| *x != 0.0));
    }
}

/// The normal samples have mean near 0 and variance near 1.
#[test]
fn samples_are_standard_normal() {
    let mut rng = SplitMix64(42);
    let n = 200_000;
    let mut sum = 0.0;
    let mut sq = 0.0;
    for _ in 0..n / 2 {
        let (a, b) = rng.next_normal_pair();
        sum += a + b;
        sq += a * a + b * b;
    }
    let mean = sum / n as f64;
    let var = sq / n as f64 - mean * mean;
    assert!(mean.abs() < 0.01, "mean {mean}");
    assert!((var - 1.0).abs() < 0.02, "variance {var}");
}
