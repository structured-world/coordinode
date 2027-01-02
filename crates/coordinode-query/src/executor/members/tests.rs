use coordinode_core::schema::definition::{PropertyDef, PropertyType};

use super::*;

/// `n.a.b…` naming `fields` below `n`.
fn path(fields: &[&str]) -> Expr {
    fields
        .iter()
        .fold(Expr::Variable("n".into()), |base, key| Expr::Property {
            base: Box::new(base),
            key: (*key).to_owned(),
        })
}

/// One field more than lie on the stack.
const LONG: [&str; INLINE_FIELDS + 1] = ["a", "b", "c", "d", "e", "f", "g"];

/// A row that leaves the statement loses every origin and no other column,
/// however many it has and whatever its other names begin with.
#[test]
fn origins_are_dropped_and_nothing_else() {
    let values = ["_x", "a", "x", "x.a", "{x"];
    let row = |origins: &[&str]| -> Row {
        let origins = origins.iter().map(|name| format!("{ORIGIN_MARK}{name}"));
        let values = values.iter().map(|name| (*name).to_owned());
        origins
            .chain(values)
            .map(|column| (column, Value::Null))
            .collect()
    };
    let mut rows = [
        row(&["a", "x", "x.a", "y"]),
        row(&["x"]),
        row(&[]),
        Row::new(),
    ];
    drop_origins(&mut rows);
    assert_eq!(rows, [row(&[]), row(&[]), row(&[]), Row::new()]);
}

/// Values merged with others' lose where they came from and keep what is in
/// them; a row leaving the statement loses both.
#[test]
fn kinds_outlive_origins_until_the_statement_ends() {
    let kinds = crate::executor::kinds::kind_column("xs");
    let origin = origin_column("xs");
    assert_eq!(kept_beside(&kinds), Some("xs"));
    assert_eq!(kept_beside(&origin), Some("xs"));
    let revision = crate::executor::revisions::column("xs");
    assert_eq!(kept_beside(&revision), Some("xs"));
    assert_eq!(kept_beside("xs"), None);
    let row = |columns: &[&str]| -> Row {
        let null = |column: &&str| ((*column).to_owned(), Value::Null);
        columns.iter().map(null).collect()
    };
    let mut rows = [row(&[&kinds, &origin, &revision, "xs"])];
    drop_origins(&mut rows);
    assert_eq!(rows, [row(&[&kinds, &revision, "xs"])]);
    drop_kept_beside(&mut rows);
    assert_eq!(rows, [row(&["xs"])]);
}

/// A read names its fields in the order they are written in, whether they lie
/// on the stack or not, and what is no read of a variable names none.
#[test]
fn a_read_names_its_fields_in_order() {
    let budget = QueryBudget::new(1 << 10);
    for fields in [&LONG[..0], &LONG[..1], &LONG[..INLINE_FIELDS], &LONG[..]] {
        let expr = path(fields);
        let mut paid = budget.empty_charge();
        let (variable, read) = read_of(&expr, &mut paid).unwrap().unwrap();
        assert_eq!((variable, &read[..]), ("n", fields));
        let (read, below) = fields_below(&expr, "z", &mut paid).unwrap();
        assert!(matches!(read, Expr::Variable(variable) if variable == "n"));
        assert_eq!(below.split_last(), Some((&"z", fields)));
        assert_eq!(variable_read(&expr), Some(("n", fields.len())));
    }
    let computed = Expr::Property {
        base: Box::new(Expr::Star),
        key: "a".into(),
    };
    let mut paid = budget.empty_charge();
    assert!(read_of(&computed, &mut paid).unwrap().is_none());
    let (read, below) = fields_below(&computed, "z", &mut paid).unwrap();
    assert!(matches!(read, Expr::Star), "what is computed: {read:?}");
    assert_eq!(&below[..], ["a", "z"]);
    assert_eq!(paid.bytes(), 0);
}

/// A list of fields that lies on the stack takes no room, and a longer one is
/// refused where there is none. Bug prevented: the seventh field allocated
/// the list with nothing charged for it.
#[test]
fn a_list_of_fields_is_charged_when_it_allocates() {
    let budget = QueryBudget::new(1);
    let mut paid = budget.empty_charge();
    let short = path(&LONG[..INLINE_FIELDS]);
    assert!(read_of(&short, &mut paid).unwrap().is_some());
    assert_eq!(paid.bytes(), 0);
    let long = path(&LONG);
    assert!(matches!(
        read_of(&long, &mut paid),
        Err(BudgetStop::Memory { .. })
    ));
    assert!(matches!(
        fields_below(&short, "z", &mut paid),
        Err(BudgetStop::Memory { .. })
    ));
}

/// A constant that is no regular expression is remembered by its place, and
/// the table of places is paid for until it is forgotten: nothing else of
/// such a constant is kept. Bug prevented: the table grew with every constant
/// of the statement outside its budget.
#[test]
fn places_of_patterns_are_paid_for_until_forgotten() {
    const PLACES: usize = 1000;
    let schemas = HashMap::new();
    let budget = Arc::new(QueryBudget::new(1 << 20));
    let cache = MemberCache::default();
    let declared = Declared::new(&schemas, &budget, &cache);
    for slot in 0..PLACES {
        assert_eq!(declared.covered_by("a", "[", Some(slot)), Ok(false));
        // Known by now: no table grows for it.
        let held = budget.memory_used();
        assert_eq!(declared.covered_by("a", "[", Some(slot)), Ok(false));
        assert_eq!(budget.memory_used(), held);
        let entry = core::mem::size_of::<(usize, Option<Arc<patterns::Kept>>)>() + 1;
        assert!(held >= (cache.patterns.lock().kept.capacity() * entry) as u64);
    }
    cache.forget();
    assert_eq!(budget.memory_used(), 0);
    assert_eq!(cache.patterns.lock().kept.capacity(), 0);

    // Room to read each pattern, and not for the places of them all.
    let budget = Arc::new(QueryBudget::new(32 << 10));
    let declared = Declared::new(&schemas, &budget, &cache);
    let refused = (0..PLACES).find_map(|slot| declared.covered_by("a", "[", Some(slot)).err());
    assert!(matches!(
        refused,
        Some(EvalError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// Making a large constant ready ends where the statement is stopped, and
/// nothing is kept of it; made ready, it costs the next row no more than the
/// row's own comparison. Bug prevented: the first row put every member of the
/// constant in order before the statement could end.
#[test]
fn a_constant_is_made_ready_within_the_statement() {
    use coordinode_core::budget::CHECK_EVERY;
    const MEMBERS: u64 = 64 * CHECK_EVERY;
    const SLOT: usize = 1;
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.add_property(
        PropertyDef::new("a", PropertyType::Document).with_unordered_members(["ops"]),
    );
    let schemas = HashMap::from([("Doc".to_owned(), Some(Arc::new(schema)))]);
    let row = Row::from([
        ("n".to_owned(), Value::Int(1)),
        ("n.__label__".to_owned(), Value::String("Doc".into())),
    ]);
    let document = |members: &mut dyn Iterator<Item = u64>| {
        let ops = rmpv::Value::Array(members.map(rmpv::Value::from).collect());
        Value::Document(rmpv::Value::Map(vec![("ops".into(), ops)]))
    };
    let constant = document(&mut (0..MEMBERS).rev());
    let other = document(&mut core::iter::once(0));
    let holds = |budget: &Arc<QueryBudget>, cache: &MemberCache, actual: &Value| {
        let declared = Declared::new(&schemas, budget, cache);
        declared.holds(&row, "n", "a", actual, &constant, Some(SLOT))
    };

    let budget = Arc::new(QueryBudget::new(1 << 30));
    budget.cancel();
    let cache = MemberCache::default();
    assert_eq!(holds(&budget, &cache, &other), Err(BudgetStop::Cancelled));
    assert!(budget.work_done() <= 2 * CHECK_EVERY, "it ended at once");
    assert_eq!(budget.memory_used(), 0, "nothing is kept of it");
    assert!(cache.ready.lock().kept.is_empty());

    let budget = Arc::new(QueryBudget::new(1 << 30));
    assert_eq!(holds(&budget, &cache, &other), Ok(false));
    let (making, kept) = (budget.work_done(), budget.memory_used());
    assert!(making >= MEMBERS, "{making}: each member counts");
    assert_eq!(holds(&budget, &cache, &other), Ok(false));
    let again = budget.work_done() - making;
    assert!(again < 16, "{again}: found by its place, not read again");
    assert_eq!(budget.memory_used(), kept, "paid for once");
    let up = document(&mut (0..MEMBERS));
    assert_eq!(holds(&budget, &cache, &up), Ok(true), "in any order");
}

/// The origin of a value names the label and the path it was read by, and is
/// charged for exactly what it allocates; of a value whose property declares
/// nothing below that path none is kept.
#[test]
fn an_origin_is_charged_for_what_it_holds() {
    let budget = Arc::new(QueryBudget::new(1 << 20));
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.add_property(
        PropertyDef::new("a", PropertyType::Document)
            .with_unordered_members(LONG[1..].iter().copied()),
    );
    let schemas = HashMap::from([("Doc".to_owned(), Some(Arc::new(schema)))]);
    let cache = MemberCache::default();
    let declared = Declared::new(&schemas, &budget, &cache);
    let row = Row::from([
        ("n".to_owned(), Value::Int(1)),
        ("n.__label__".to_owned(), Value::String("Doc".into())),
    ]);

    let mut kept = budget.empty_charge();
    let origin = declared
        .origin_of(&path(&LONG), &row, &mut kept)
        .unwrap()
        .unwrap();
    let named: Vec<Value> = core::iter::once("Doc")
        .chain(LONG)
        .map(|name| Value::String(name.to_owned()))
        .collect();
    assert_eq!(kept.bytes(), origin.allocated_bytes());
    assert_eq!(origin, Value::Array(named));
    assert!(cache.made_origins());

    let mut kept = budget.empty_charge();
    let other = declared.origin_of(&path(&["a", "x"]), &row, &mut kept);
    assert_eq!(other.unwrap(), None);
    assert_eq!(kept.bytes(), 0);
}
