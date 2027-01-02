//! What each fusion strategy makes of the scores of one method, before it is
//! summed over the methods.

use super::{ExecutionError, Scale, add_reciprocal_ranks};
use coordinode_core::budget::{BudgetStop, QueryBudget};

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// What a method with `scores` adds to each row on `scale` at `weight`.
fn added(scale: Scale, scores: &[Option<f64>], weight: f64) -> Vec<f64> {
    let mut fused = vec![0.0; scores.len()];
    scale.add(scores, weight, &mut fused);
    fused
}

fn assert_all(found: &[f64], expected: &[f64]) {
    assert!(
        found.len() == expected.len() && found.iter().zip(expected).all(|(a, b)| approx_eq(*a, *b)),
        "{found:?} is not {expected:?}"
    );
}

/// The least score is 0, the greatest 1, one between them its share of the
/// range; a row without a score gains nothing.
#[test]
fn a_range_scales_scores_to_the_unit_interval() {
    let scores = [Some(1.0), Some(2.0), Some(4.0), None];
    let scale = Scale::of_range(&scores).expect("a range");
    assert_all(&added(scale, &scores, 1.0), &[0.0, 1.0 / 3.0, 1.0, 0.0]);
}

/// Equal scores, one score and none have no range to scale by.
#[test]
fn scores_without_a_range_have_no_scale() {
    for scores in [
        &[Some(5.0), Some(5.0), None][..],
        &[Some(5.0)],
        &[None, None],
        &[],
    ] {
        assert_eq!(Scale::of_range(scores), None, "{scores:?}");
    }
}

/// Deviations of -1.5, -0.5, 0.5 and 1.5 from the mean 2.5 over the standard
/// deviation of the four scores, the square root of 5/4.
#[test]
fn a_deviation_scales_scores_to_zero_mean_and_unit_deviation() {
    let scores = [Some(1.0), Some(2.0), Some(3.0), Some(4.0)];
    let sigma = (5.0_f64 / 4.0).sqrt();
    let scale = Scale::of_deviation(&scores).expect("a deviation");
    let expected = [-1.5 / sigma, -0.5 / sigma, 0.5 / sigma, 1.5 / sigma];
    assert_all(&added(scale, &scores, 1.0), &expected);
    // A row without a score is no part of the mean.
    let sparse = [None, Some(1.0), Some(2.0), None, Some(3.0), Some(4.0)];
    assert_eq!(Scale::of_deviation(&sparse), Some(scale));
}

/// Scores that do not deviate, and fewer than two, have no scale.
#[test]
fn scores_without_a_deviation_have_no_scale() {
    for scores in [
        &[Some(7.0), Some(7.0), Some(7.0)][..],
        &[Some(1.0), None, None],
        &[None],
        &[],
    ] {
        assert_eq!(Scale::of_deviation(scores), None, "{scores:?}");
    }
}

/// Two methods of opposite preference, weighted 0.6 and 0.4: each brought to
/// the unit interval first, so the larger numbers of the second do not count
/// for more.
#[test]
fn weighted_methods_sum_on_a_shared_scale() {
    let vector = [Some(0.0), Some(0.5), Some(1.0)];
    let text = [Some(10.0), Some(5.0), Some(0.0)];
    let mut fused = vec![0.0; 3];
    for (scores, weight) in [(&vector, 0.6), (&text, 0.4)] {
        let scale = Scale::of_range(scores).expect("a range");
        scale.add(scores, weight, &mut fused);
    }
    assert_all(&fused, &[0.4, 0.5, 0.6]);
}

/// Rows of equal score share a rank and the next one counts them all; a row
/// without a score ranks after every row that has one.
#[test]
fn reciprocal_ranks_are_shared_by_equal_scores() -> Result<(), ExecutionError> {
    let budget = QueryBudget::new(1 << 20);
    let scores = [Some(3.0), Some(9.0), None, Some(3.0), Some(1.0), None];
    let mut fused = vec![0.5; scores.len()];
    add_reciprocal_ranks(&scores, 60.0, &mut fused, &budget)?;
    let ranks = [2.0, 1.0, 5.0, 2.0, 4.0, 5.0];
    let expected = ranks.map(|rank| 0.5 + 1.0 / (60.0 + rank));
    assert_all(&fused, &expected);
    assert_eq!(budget.memory_used(), 0, "the order is released");
    Ok(())
}

/// The order of the scores is paid for before it is made.
#[test]
fn ranking_past_the_budget_is_refused() {
    let budget = QueryBudget::new(64);
    let scores = [Some(1.0); 64];
    let mut fused = vec![0.0; scores.len()];
    let refused = add_reciprocal_ranks(&scores, 60.0, &mut fused, &budget);
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { limit: 64, .. }))
        ),
        "{refused:?}"
    );
    assert!(fused.iter().all(|score| *score == 0.0), "nothing was added");
}
