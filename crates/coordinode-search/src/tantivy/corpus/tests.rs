use super::*;

fn toks(words: &[&str]) -> Vec<String> {
    words.iter().map(ToString::to_string).collect()
}

/// A document counts once toward each distinct term it holds and by its
/// position count toward the tokens; removing it undoes exactly that.
#[test]
fn add_and_remove_are_exact_inverses() {
    let mut corpus = Corpus::default();
    corpus.add(&toks(&["rust", "graph", "rust"]));
    corpus.add(&toks(&["graph"]));
    assert_eq!((corpus.docs, corpus.tokens), (2, 4));
    assert_eq!(corpus.df.count("rust"), 1);
    assert_eq!(corpus.df.count("graph"), 2);

    corpus.remove(&toks(&["rust", "graph", "rust"]));
    assert_eq!((corpus.docs, corpus.tokens), (1, 1));
    assert_eq!(corpus.df.count("rust"), 0, "no document holds it");
    assert_eq!(corpus.df.count("graph"), 1);
    assert_eq!(
        corpus.df.iter().collect::<Vec<_>>(),
        [("graph", 1)],
        "a term no document holds is gone"
    );
}

/// A snapshot keeps the counts it was taken with while the original counts
/// on, a term gone and a term new since among them. Bug prevented: a search
/// scored with the statistics of documents its commit does not hold.
#[test]
fn a_snapshot_keeps_its_counts_while_the_original_changes() {
    let mut corpus = Corpus::default();
    corpus.add(&toks(&["fox", "den"]));
    corpus.add(&toks(&["fox"]));
    let before = corpus.clone();

    corpus.remove(&toks(&["fox", "den"]));
    corpus.add(&toks(&["hen"]));
    let counts = |corpus: &Corpus| ["fox", "den", "hen"].map(|term| corpus.df.count(term));
    assert_eq!(counts(&before), [2, 1, 0]);
    assert_eq!((before.docs, before.tokens), (2, 3));
    assert_eq!(counts(&corpus), [1, 0, 1]);

    // A snapshot of the changed counts, taken while the first one lives.
    let between = corpus.clone();
    corpus.add(&toks(&["den"]));
    assert_eq!(counts(&between), [1, 0, 1]);
    assert_eq!(counts(&before), [2, 1, 0]);
    assert_eq!(counts(&corpus), [1, 1, 1]);
}

/// Counts kept apart for a snapshot are the same counts: equal to a corpus
/// that counted the same documents alone, before and after they are folded.
#[test]
fn counts_kept_apart_equal_the_same_counts_folded() {
    let mut alone = Corpus::default();
    let mut shared = Corpus::default();
    let mut snapshots = Vec::new();
    for i in 0..200_u32 {
        let words = toks(&["every", &format!("only{i}"), &format!("some{}", i % 7)]);
        alone.add(&words);
        snapshots.push((u64::from(i), shared.clone()));
        shared.add(&words);
        if i % 3 == 0 {
            alone.remove(&words);
            shared.remove(&words);
        }
        assert_eq!(shared, alone, "after document {i}");
    }
    // Every document of three counted ones is gone again.
    let held = |i: u64| i - i.div_ceil(3);
    for (i, snapshot) in &snapshots {
        assert_eq!(snapshot.df.count("every"), held(*i), "snapshot {i}");
    }
    drop(snapshots);
    // Nobody shares the counts now: the next change folds them.
    let last = toks(&["last"]);
    alone.add(&last);
    shared.add(&last);
    assert!(shared.df.changed.is_empty());
    assert_eq!(shared, alone);
    shared.add(&last);
    assert_ne!(shared, alone);
}

/// A whole part leaves at once, from shared counts too.
#[test]
fn a_part_is_subtracted_whole() {
    let mut corpus = Corpus::default();
    corpus.add(&toks(&["fox", "den"]));
    corpus.add(&toks(&["fox", "hen"]));
    let mut part = Corpus::default();
    part.add(&toks(&["fox", "hen"]));
    let before = corpus.clone();

    corpus.subtract(&part);
    let mut left = Corpus::default();
    left.add(&toks(&["fox", "den"]));
    assert_eq!(corpus, left);
    assert_eq!(before.df.count("hen"), 1);
}

/// A change applies to a base statistic and refuses one it would take below
/// zero.
#[test]
fn a_change_applies_and_refuses_underflow() {
    assert_eq!(CorpusChange::apply(10, 2, 3), Some(9));
    assert_eq!(CorpusChange::apply(1, 0, 2), None);
}
