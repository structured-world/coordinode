#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::budget::CancelFlag;

use super::*;

const AMPLE: u64 = 1 << 30;

fn once(text: &str, pattern: &str) -> bool {
    covers_once(text, pattern, &QueryBudget::new(AMPLE)).unwrap()
}

/// `len` letters `a` and `b` in an order that repeats no short stretch.
fn scattered(len: usize) -> String {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let letters = core::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if state >> 63 == 0 { 'a' } else { 'b' }
    });
    letters.take(len).collect()
}

/// A pattern covers a text from its first character to its last, or does not
/// match it.
#[test]
fn a_pattern_covers_the_whole_text() {
    for (text, pattern, covers) in [
        ("", "", true),
        ("a", "", false),
        ("", "a*", true),
        ("hello", "h.*o", true),
        ("hello", "ell", false),
        ("hello", "hell", false),
        ("ab", "a|ab", true),
        ("a\nb", "a.b", false),
        ("a\n", "a", false),
        ("a\nb", "(?s)a.b", true),
        ("ÄÖ", "(?i)äö", true),
        ("漢字", ".{2}", true),
        ("漢字", ".{6}", false),
        ("ab", "^ab$", true),
        ("ab", "a^b", false),
        ("ab", "(?x) a b # both", true),
    ] {
        assert_eq!(once(text, pattern), covers, "{text:?} =~ {pattern:?}");
    }
}

/// What does not parse matches nothing. Bug prevented: a pattern closing a
/// group it did not open closed the one it was wrapped in, and matched a part
/// of the text.
#[test]
fn what_is_no_expression_matches_nothing() {
    for pattern in ["[", "(", ")", "a)|(b", "*", r"\p{Nothing}"] {
        for text in ["", "a", "ab", "xb", pattern] {
            assert!(!once(text, pattern), "{text:?} =~ {pattern:?}");
        }
    }
}

/// The cache cannot tell a word boundary beside a character of several bytes:
/// the text is walked without it, and the next one uses it again.
#[test]
fn a_word_boundary_is_told_for_any_text() {
    let budget = Arc::new(QueryBudget::new(AMPLE));
    let kept = Kept::new(r".*\bword\b.*", &budget).unwrap().unwrap();
    for (text, covers) in [
        ("a word", true),
        ("a sword", false),
        ("ä word ä", true),
        ("äword", false),
        ("a word", true),
    ] {
        assert_eq!(kept.covers(text, &budget), Ok(covers), "{text}");
    }
    let idle = kept.idle.lock();
    let search = &idle.as_ref().unwrap().search;
    assert!(search.cached.is_some() && search.walk.is_some() && !search.no_room);
}

/// The walk without the cache answers as the search with it does, and is not
/// confused by a text that ended it early.
#[test]
fn both_ways_through_a_pattern_agree() {
    let budget = QueryBudget::new(AMPLE);
    let texts = ["", "a", "ab", "aab", "b", "a b", "ж", "жa", "word", "a\n"];
    for pattern in [
        "",
        "a",
        "a*",
        "(a|b)*",
        "a+b?",
        "[^a]",
        ".",
        ".*",
        "(|a)+",
        "^a$",
        "(?m)^a$\n?",
        r"\w+",
        "(a*)*b",
        "a{2}b",
        "(?-u:a)",
        "ж?a",
    ] {
        let mut paid = Paid::Evaluation(budget.empty_charge());
        let made = Pattern::new(pattern, &budget, &mut paid).unwrap().unwrap();
        let mut work = BatchedWork::new(&budget);
        let (mut cached, mut walked) = (Search::default(), Search::default());
        walked.no_room = true;
        for text in texts {
            let mut covers = |search| made.covers(text, search, &mut paid, &mut work).unwrap();
            assert_eq!(
                covers(&mut walked),
                covers(&mut cached),
                "{text:?} =~ {pattern:?}"
            );
        }
        assert!(cached.walk.is_none() && walked.cached.is_none());
    }
}

std::thread_local! {
    /// What cancels the statement, and after how many more checks.
    static CANCELS: core::cell::RefCell<Option<(CancelFlag, u32)>> =
        const { core::cell::RefCell::new(None) };
}

/// A clock that stands still and cancels the statement as it is looked at.
fn cancelling_clock() -> u64 {
    CANCELS.with_borrow_mut(|cancels| {
        if let Some((flag, left)) = cancels {
            *left -= 1;
            if *left == 0 {
                flag.cancel();
                *cancels = None;
            }
        }
    });
    0
}

/// A statement cancelled while a long text is walked without the cache stops
/// there. Left alone, it finds the word at the end. Bug prevented: the walk
/// was one call of a library that asks nobody before the text ends.
#[test]
fn a_walk_is_cancelled_midway() {
    let text = format!("ä {} word", "x".repeat(64 << 10));
    let pattern = r".*\bword";
    assert!(once(&text, pattern));
    assert!(!once(&text[..text.len() - 1], pattern));

    let flag = CancelFlag::new();
    let budget = QueryBudget::new(AMPLE)
        .with_cancel(flag.clone())
        .with_deadline(1, cancelling_clock);
    let budget = Arc::new(budget);
    let kept = Kept::new(pattern, &budget).unwrap().unwrap();
    let before = budget.work_done();
    CANCELS.set(Some((flag, 3)));
    assert_eq!(kept.covers(&text, &budget), Err(BudgetStop::Cancelled));
    let walked = budget.work_done() - before;
    // Past the first batches, and far from the end: a byte counts for one or
    // more.
    assert!(
        walked > 3 * CHECK_EVERY && walked < text.len() as u64 / 4,
        "{walked}"
    );
}

/// Short texts add to the shared count together, not one by one.
#[test]
fn short_texts_are_counted_together() {
    let budget = Arc::new(QueryBudget::new(AMPLE));
    let kept = Kept::new("abc", &budget).unwrap().unwrap();
    let before = budget.work_done();
    for _ in 0..CHECK_EVERY / 3 {
        assert_eq!(kept.covers("abc", &budget), Ok(true));
    }
    assert_eq!(budget.work_done(), before);
    assert_eq!(kept.covers("abc", &budget), Ok(true));
    assert!(budget.work_done() >= before + CHECK_EVERY);
    budget.cancel();
    let stopped = (0..CHECK_EVERY).find_map(|_| kept.covers("abc", &budget).err());
    assert_eq!(stopped, Some(BudgetStop::Cancelled));
}

/// Without room for the cache the answers are the same. The room given is
/// what the pattern takes and the walk, short of the cache's growth.
#[test]
fn an_answer_does_not_depend_on_the_room() {
    let pattern = "(a|b)*a(a|b){60}";
    let text = scattered(16 << 10);
    let at = text.len() - 61;
    let covers = text.as_bytes()[at] == b'a';
    let ample = QueryBudget::new(AMPLE);
    assert_eq!(covers_once(&text, pattern, &ample), Ok(covers));
    let short = 256 << 10;
    assert!(ample.memory_peak() > short, "{}", ample.memory_peak());
    let budget = Arc::new(QueryBudget::new(short));
    let kept = Kept::new(pattern, &budget).unwrap().unwrap();
    assert_eq!(kept.covers(&text, &budget), Ok(covers));
    assert!(kept.idle.lock().as_ref().unwrap().search.no_room);
    assert!(budget.memory_peak() <= short);
}

/// A short pattern asks for little, a large one for what it takes, and one
/// the budget has no room for is refused: it is not an expression that
/// matches nothing.
#[test]
fn a_pattern_is_refused_only_for_room() {
    let small = QueryBudget::new(64 << 10);
    assert_eq!(covers_once("abc", "abc", &small), Ok(true));
    assert_eq!(small.memory_used(), 0);
    let large = r"\w{100}";
    let text = "ж".repeat(100);
    assert!(once(&text, large));
    let budget = QueryBudget::new(4 << 20);
    assert!(matches!(
        covers_once(&text, large, &budget),
        Err(EvalError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(budget.memory_used(), 0);
}

/// A kept pattern is paid for while it is kept, its cache once however many
/// times it meets the texts whose states are in it.
#[test]
fn a_kept_pattern_is_paid_for_once() {
    let budget = Arc::new(QueryBudget::new(AMPLE));
    let kept = Kept::new("[a-c]+", &budget).unwrap().unwrap();
    let made = budget.memory_used();
    assert!(made > 0);
    let search = || {
        assert_eq!(kept.covers("abd", &budget), Ok(false));
        assert_eq!(kept.covers("cba", &budget), Ok(true));
    };
    // Every state the two texts reach is made the first time; the second pays
    // for what a cache that holds them all may still add.
    search();
    search();
    let searched = budget.memory_used();
    assert!(searched > made);
    for _ in 0..100 {
        search();
    }
    assert_eq!(budget.memory_used(), searched);
    drop(kept);
    assert_eq!(budget.memory_used(), 0);
}

/// A cancelled statement stops inside a long text and before a pattern is
/// built.
#[test]
fn a_cancelled_statement_stops() {
    let budget = Arc::new(QueryBudget::new(AMPLE));
    let kept = Kept::new("a*", &budget).unwrap().unwrap();
    budget.cancel();
    let text = "a".repeat(4 * CHECK_EVERY as usize);
    assert_eq!(kept.covers(&text, &budget), Err(BudgetStop::Cancelled));
    // One that does not parse is not told from others by a statement that is
    // over.
    for pattern in ["a*", "["] {
        let cancelled = EvalError::Budget(BudgetStop::Cancelled);
        assert_eq!(Kept::new(pattern, &budget).err(), Some(cancelled.clone()));
        assert_eq!(covers_once("a", pattern, &budget), Err(cancelled));
    }
    assert!(!once("a", "["));
}

/// Making a pattern looks whether the statement goes on after every part of
/// the work that may take long, the last one included.
#[test]
fn making_a_pattern_is_cancelled_between_its_parts() {
    let made = |pattern: &str, looks: u32| {
        let flag = CancelFlag::new();
        let budget = QueryBudget::new(AMPLE)
            .with_cancel(flag.clone())
            .with_deadline(1, cancelling_clock);
        CANCELS.set(Some((flag, looks)));
        let mut paid = Paid::Evaluation(budget.empty_charge());
        let made = Pattern::new(pattern, &budget, &mut paid);
        CANCELS.set(None);
        made.map(|made| made.is_some())
    };
    let cancelled = Err(EvalError::Budget(BudgetStop::Cancelled));
    // The clock is read after the flag: what it cancels the next look sees.
    // Before reading, after it, after the automaton, after the cache's part.
    for looks in 1..=3 {
        assert_eq!(made("abc", looks), cancelled, "at {looks}");
    }
    assert_eq!(made("abc", 4), Ok(true));
    assert_eq!(made("[", 1), cancelled);
    // One tried in more than one size is looked at after each.
    for looks in 1..=5 {
        assert_eq!(made(r"\w{10}", looks), cancelled, "at {looks}");
    }
}
