use super::*;

const AMPLE: u64 = 1 << 20;

fn string(text: &str) -> Value {
    Value::String(text.to_owned())
}

fn strings<const N: usize>(texts: [&str; N]) -> Value {
    Value::Array(texts.map(string).to_vec())
}

type Function =
    for<'v, 'b> fn(Arguments<'v, 'b>, &'b QueryBudget) -> Result<Evaluated<'v, 'b>, BudgetStop>;

/// The answer of `function` on `given` as read from a row, charged for exactly
/// what it allocates.
fn answer(function: Function, given: &[Value]) -> Value {
    let budget = QueryBudget::new(AMPLE);
    let args = given.iter().map(Evaluated::Borrowed).collect();
    let answer = function(args, &budget).expect("within the budget");
    let paid = match &answer {
        Evaluated::Borrowed(_) => 0,
        Evaluated::Owned { value, .. } => value.held_bytes() - SLOT,
    };
    assert_eq!(budget.memory_used(), paid, "{answer:?}");
    answer.as_value().clone()
}

/// What a refusal of the budget is; nothing else is expected here.
fn stopped(error: EvalError) -> BudgetStop {
    match error {
        EvalError::Budget(stop) => stop,
        other => panic!("{other}"),
    }
}

fn split_whole<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    let mut args = args.into_iter();
    let (whole, delimiters) = (args.next().unwrap(), args.next().unwrap());
    split(whole, &Placed::Value(delimiters), budget).map_err(stopped)
}

fn text_of<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    to_string(first(args), budget)
}

fn to_string_list<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    use crate::executor::eval::ReadInPlace;
    let list = Placed::Value(first(args));
    ReadInPlace::ToStringList.of(list, budget).map_err(stopped)
}

fn lower<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    cased(args, budget, char::to_lowercase, str::to_lowercase)
}

fn upper<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    cased(args, budget, char::to_uppercase, str::to_uppercase)
}

fn trimmed<'v, 'b>(
    args: Arguments<'v, 'b>,
    budget: &'b QueryBudget,
) -> Result<Evaluated<'v, 'b>, BudgetStop> {
    part(args, budget, str::trim)
}

/// `function` on `given` is refused when the budget is one byte short of what
/// it charges at most, and holds nothing then.
fn refused_a_byte_short(function: Function, given: &[Value]) {
    let args = || given.iter().map(Evaluated::Borrowed).collect();
    let ample = QueryBudget::new(AMPLE);
    function(args(), &ample).expect("within the budget");
    let short = QueryBudget::new(ample.memory_peak() - 1);
    assert!(matches!(
        function(args(), &short),
        Err(BudgetStop::Memory { .. })
    ));
    assert_eq!(short.memory_used(), 0);
}

/// `replace` answers what the standard library's does, for a search that is
/// absent, adjacent, at the ends, empty, or longer than its replacement.
#[test]
fn replace_matches_the_standard_library() {
    for original in ["", "q", "aqqb", "qaq", "żółw", "none"] {
        for search in ["", "q", "qq", "ó", "longer than the text"] {
            for with in ["", "q", "ß", "replacement"] {
                let given = [string(original), string(search), string(with)];
                assert_eq!(
                    answer(replace, &given),
                    Value::String(original.replace(search, with)),
                    "{given:?}"
                );
            }
        }
    }
    let null = [string("a"), Value::Null, string("b")];
    assert_eq!(answer(replace, &null), Value::Null);
}

/// An answer that is the whole argument is the argument, neither copied nor
/// charged.
#[test]
fn an_unchanged_text_is_not_copied() {
    let budget = QueryBudget::new(0);
    let whole = string("żółw");
    let count = Value::Int(9);
    let zero = Value::Int(0);
    let absent = string("q");
    let cases: [(Function, Vec<&Value>); 7] = [
        (replace, vec![&whole, &absent, &whole]),
        (left, vec![&whole, &count]),
        (right, vec![&whole, &count]),
        (substring, vec![&whole, &zero]),
        (trimmed, vec![&whole]),
        (text_of, vec![&whole]),
        (normalize, vec![&whole]),
    ];
    for (at, (function, given)) in cases.into_iter().enumerate() {
        let args = given.into_iter().map(Evaluated::Borrowed).collect();
        let answer = function(args, &budget).expect("nothing to charge");
        assert!(core::ptr::eq(answer.as_value(), &whole), "case {at}");
    }
}

/// Cuts count characters, and give NULL for a negative count.
#[test]
fn cuts_count_characters() {
    let text = string("żółw");
    let n = Value::Int;
    for (function, given, expected) in [
        (left as Function, vec![n(2)], "żó"),
        (left, vec![n(0)], ""),
        (right, vec![n(3)], "ółw"),
        (right, vec![n(0)], ""),
        (substring, vec![n(1), n(2)], "ół"),
        (substring, vec![n(3)], "w"),
        (substring, vec![n(4)], ""),
        (substring, vec![n(9), n(9)], ""),
        (substring, vec![n(1), n(i64::MAX)], "ółw"),
    ] {
        let mut args = vec![text.clone()];
        args.extend(given);
        assert_eq!(answer(function, &args), string(expected), "{args:?}");
    }
    for (function, given) in [
        (left as Function, vec![n(-1)]),
        (right, vec![n(-1)]),
        (substring, vec![n(-1)]),
        (substring, vec![n(0), n(-1)]),
    ] {
        let mut args = vec![text.clone()];
        args.extend(given);
        assert_eq!(answer(function, &args), Value::Null, "{args:?}");
    }
}

/// Texts that keep, lose and gain bytes in the other case, and a final sigma,
/// convert as the standard library converts them.
#[test]
fn case_conversion_is_charged_for_a_text_that_grows() {
    for text in [
        "",
        "MiXed",
        "ΟΔΟΣ ὈΔΥΣΣΕΎΣ",
        "Ⱥ",
        "straße ŉ ΐ",
        "İstanbul K",
    ] {
        let given = [string(text)];
        assert_eq!(answer(lower, &given), Value::String(text.to_lowercase()));
        assert_eq!(answer(upper, &given), Value::String(text.to_uppercase()));
    }
    refused_a_byte_short(upper, &[string("ΐΐΐΐ")]);
}

#[test]
fn reverse_turns_texts_and_lists_around() {
    assert_eq!(answer(reverse, &[string("żółw")]), string("włóż"));
    let list = strings(["a", "bc", "d"]);
    assert_eq!(answer(reverse, &[list]), strings(["d", "bc", "a"]));
    assert_eq!(answer(reverse, &[strings([])]), strings([]));
    assert_eq!(answer(reverse, &[Value::Int(1)]), Value::Null);
}

/// A made list is turned around in place: no second one is charged for.
#[test]
fn a_made_list_is_reversed_where_it_is() {
    let budget = QueryBudget::new(AMPLE);
    let list = Evaluated::copy_of(&strings(["a", "b"]), &budget).unwrap();
    let paid = budget.memory_used();
    let reversed = reverse(core::iter::once(list).collect(), &budget).unwrap();
    assert_eq!(reversed.as_value(), &strings(["b", "a"]));
    assert_eq!(budget.memory_peak(), paid);
}

/// Several delimiters split one after another, whatever their number: more
/// than fit on the stack, repeated, one inside another. Expected order: that
/// of the text.
#[test]
fn split_applies_every_delimiter() {
    let split_on = |text: &str, delimiters: Value| answer(split_whole, &[string(text), delimiters]);
    assert_eq!(
        split_on("a,b,,c", string(",")),
        strings(["a", "b", "", "c"])
    );
    assert_eq!(split_on("", string(",")), strings([""]));
    assert_eq!(split_on("a,b", string("")), strings(["a,b"]));
    assert_eq!(split_on("a,b", strings([])), strings(["a,b"]));
    assert_eq!(
        split_on("a,b;c,d", strings([",", ";", "", ","])),
        strings(["a", "b", "c", "d"])
    );
    assert_eq!(
        split_on("a--b-c", strings(["--", "-"])),
        strings(["a", "b", "c"])
    );
    assert_eq!(
        split_on("a--b-c", strings(["-", "--"])),
        strings(["a", "", "b", "c"])
    );
    let many = strings(["1", "2", "3", "4", "5", "6"]);
    assert_eq!(
        split_on("a6b5c4d3e2f1g", many),
        strings(["a", "b", "c", "d", "e", "f", "g"])
    );
    assert_eq!(split_on("a", Value::Int(1)), Value::Null);
    refused_a_byte_short(split_whole, &[string("a,b"), string(",")]);
}

/// As many delimiters as a parameter brings nest without a call for each.
#[test]
fn a_long_list_of_delimiters_does_not_exhaust_the_stack() {
    let delimiters = Value::Array(vec![string("x"); 100_000]);
    let budget = QueryBudget::new(1 << 30);
    let (text, expected) = (string("axb"), strings(["a", "b"]));
    let args = [&text, &delimiters].map(Evaluated::Borrowed);
    let parts = split_whole(args.into_iter().collect(), &budget).unwrap();
    assert_eq!(parts.as_value(), &expected);
}

/// Delimiters that are nowhere in a text each have all of it searched, and a
/// split ends within one search of the statement being cancelled or running
/// out of time, in the walk that measures the parts and in the one that makes
/// them. Bug prevented: thousands of such delimiters searched gigabytes with
/// no check between them.
#[test]
fn a_search_that_finds_nothing_still_stops_the_split() {
    use core::sync::atomic::{AtomicU64, Ordering};
    const DELIMITERS: u64 = 64;
    /// Each reading of the clock is one check: it moves on by one.
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    fn clock() -> u64 {
        CHECKS.fetch_add(1, Ordering::Relaxed)
    }
    let text = string(&"a".repeat(1 << 20));
    let delimiters = Value::Array(
        (0..DELIMITERS)
            .map(|n| Value::String(format!("b{n}")))
            .collect(),
    );
    let split_with = |budget: &QueryBudget| {
        let args = [&text, &delimiters].map(Evaluated::Borrowed);
        split_whole(args.into_iter().collect(), budget)
            .map(|parts| assert_eq!(parts.as_value(), &Value::Array(vec![text.clone()])))
    };
    // One check per search in either walk, and the last one.
    let until = |deadline| QueryBudget::new(1 << 30).with_deadline(deadline, clock);
    let stopped_at = |deadline: u64| {
        CHECKS.store(0, Ordering::Relaxed);
        let stopped = split_with(&until(deadline));
        (stopped, CHECKS.load(Ordering::Relaxed))
    };
    assert_eq!(stopped_at(u64::MAX), (Ok(()), 2 * DELIMITERS + 1));
    for deadline in [0, DELIMITERS / 2, DELIMITERS + DELIMITERS / 2] {
        assert_eq!(
            stopped_at(deadline),
            (Err(BudgetStop::Deadline), deadline + 1)
        );
    }

    let cancelled = QueryBudget::new(1 << 30);
    cancelled.cancel();
    assert_eq!(split_with(&cancelled), Err(BudgetStop::Cancelled));
    assert!(cancelled.work_done() < 2 * (1 << 20) / SEARCHED_PER_UNIT as u64);
    assert_eq!(cancelled.memory_used(), 0);
}

#[test]
fn numbers_and_truth_values_convert_to_text() {
    for (value, expected) in [
        (Value::Int(i64::MIN), i64::MIN.to_string()),
        (Value::Float(f64::MIN), f64::MIN.to_string()),
        (Value::Float(5e-324), 5e-324_f64.to_string()),
        (Value::Float(f64::NAN), f64::NAN.to_string()),
        (Value::Bool(true), "true".to_owned()),
    ] {
        assert_eq!(
            answer(text_of, core::slice::from_ref(&value)),
            Value::String(expected),
            "{value:?}"
        );
    }
    assert_eq!(answer(text_of, &[strings(["a"])]), Value::Null);
    let mixed = Value::Array(vec![Value::Int(7), string("a"), Value::Null, strings([])]);
    assert_eq!(
        answer(to_string_list, core::slice::from_ref(&mixed)),
        Value::Array(vec![string("7"), string("a"), Value::Null, Value::Null])
    );
    refused_a_byte_short(to_string_list, &[mixed]);
}

/// Every form answers what the library gives for it, by any case of its name;
/// a run of marks long enough to be held on the heap is charged for.
#[test]
fn normal_forms_are_charged_with_the_marks_they_reorder() {
    let marks = format!("e{}", "\u{0344}\u{0323}".repeat(64));
    for text in ["e\u{301}", "ﬁé", "가각", marks.as_str()] {
        for (form, expected) in [
            ("nfc", text.nfc().collect::<String>()),
            ("NFD", text.nfd().collect()),
            ("NfkC", text.nfkc().collect()),
            ("NFKD", text.nfkd().collect()),
        ] {
            assert_eq!(
                answer(normalize, &[string(text), string(form)]),
                Value::String(expected),
                "{form} of {text}"
            );
        }
    }
    assert_eq!(answer(normalize, &[string("e\u{301}")]), string("é"));
    assert_eq!(
        answer(normalize, &[string("a"), string("NFX")]),
        Value::Null
    );
    assert_eq!(reordering_bytes("plain é", false), 0);
    assert!(reordering_bytes(&marks, false) > marks.len() as u64);
}
