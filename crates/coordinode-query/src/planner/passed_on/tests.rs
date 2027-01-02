use super::*;

/// What each UNWIND of `query` is told nothing above it reads, sorted, the
/// last UNWIND first.
fn unread_above(query: &str) -> Vec<Vec<String>> {
    fn walk(op: &mut LogicalOp, told: &mut Vec<Vec<String>>) {
        if let LogicalOp::Unwind { unread_above, .. } = op {
            let mut unread = unread_above.clone();
            unread.sort_unstable();
            told.push(unread);
        }
        op.for_each_input_mut(&mut |input| walk(input, told));
    }
    let ast = crate::cypher::parse(query).expect(query);
    let mut plan = crate::planner::build_logical_plan(&ast).expect(query);
    let mut told = Vec::new();
    walk(&mut plan.root, &mut told);
    told
}

/// A variable ends with the last operator to read it, up to the projection or
/// aggregation the rows end in, whatever a later one names.
#[test]
fn an_unwind_is_told_what_is_not_read_up_to_the_next_projection() {
    for (after, unread) in [
        ("RETURN x", &["d", "e"][..]),
        ("RETURN count(x) AS n", &["d", "e"]),
        ("RETURN count(*) AS n", &["d", "e"]),
        ("RETURN x + d.a AS s", &["e"]),
        ("RETURN x ORDER BY e", &["d"]),
        ("WITH x WHERE x > 1 RETURN x", &["d", "e"]),
        ("WITH x AS e, 1 AS d RETURN d, e", &["d", "e"]),
        ("RETURN [e IN x | e] AS l", &["d", "e"]),
        ("RETURN collect(x) AS l, e", &["d"]),
    ] {
        let query = format!("WITH {{l: [1]}} AS d, 2 AS e UNWIND d.l AS x {after}");
        assert_eq!(unread_above(&query), [unread], "{query}");
    }
    // The element hides what its row had of that name; the one below it ends
    // there.
    let hiding = "WITH {l: [1]} AS d UNWIND d.l AS d RETURN d";
    assert_eq!(unread_above(hiding), [["d"]]);
    // A quoted name is a variable of its own, not a property of the one that
    // ends.
    let quoted = "WITH [1] AS d, 2 AS `d.l` UNWIND d AS x RETURN x + `d.l` AS out";
    assert_eq!(unread_above(quoted), [["d"]]);
    // An element nothing reads ends at the next UNWIND.
    let unused = "WITH [1] AS l, [2] AS m UNWIND l AS x UNWIND m AS y RETURN y";
    assert_eq!(unread_above(unused), [vec!["m", "x"], vec!["l"]]);
}

/// Where what is above may read any column, the rows keep them all.
#[test]
fn an_unwind_below_what_may_read_anything_keeps_every_column() {
    for after in [
        "MATCH (n:N {i: x}) RETURN n.i AS i",
        "CREATE (:N {i: x})",
        "RETURN COUNT { MATCH (n:N) WHERE n.i = x } AS n",
        "SET d.i = x",
        "WITH * RETURN x",
    ] {
        let query = format!("MATCH (d:D) UNWIND d.l AS x {after}");
        assert_eq!(unread_above(&query), [Vec::<String>::new()], "{query}");
    }
}

/// However long a chain of UNWINDs is, and whatever is read of all of them at
/// its end, the plan holds each name once at most.
#[test]
fn a_chain_of_unwinds_keeps_each_name_once() {
    const LINKS: usize = 64;
    let mut chain = "WITH [[1]] AS x0".to_owned();
    for link in 1..=LINKS {
        chain += &format!(" UNWIND x{} AS x{link}", link - 1);
    }
    // Each list ends where it is unwound.
    let told = unread_above(&format!("{chain} RETURN x{LINKS}"));
    let ended: Vec<_> = (0..LINKS).rev().map(|at| vec![format!("x{at}")]).collect();
    assert_eq!(told, ended);
    // All of them are read above the last: none ends in the chain.
    let all: Vec<_> = (0..=LINKS).map(|at| format!("x{at}")).collect();
    let told = unread_above(&format!("{chain} RETURN [{}] AS l", all.join(", ")));
    assert_eq!(told, vec![Vec::<String>::new(); LINKS]);
}
