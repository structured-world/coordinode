use super::*;

/// Semicolons separate statements only outside strings, quoted
/// identifiers, dollar quotes and comments; blank statements are left out.
#[test]
fn a_simple_query_splits_at_its_separating_semicolons() {
    assert_eq!(
        statements("SELECT 1; SELECT 2 ;SELECT 3"),
        ["SELECT 1", "SELECT 2", "SELECT 3"]
    );
    assert_eq!(statements("SELECT 1;"), ["SELECT 1"]);
    assert_eq!(statements(" ; ;; "), Vec::<&str>::new());
    assert_eq!(
        statements("INSERT INTO t VALUES ('a;b', 'it''s; fine'); SELECT 1"),
        ["INSERT INTO t VALUES ('a;b', 'it''s; fine')", "SELECT 1"]
    );
    assert_eq!(
        statements(r"SELECT E'a\';b'; SELECT 2"),
        [r"SELECT E'a\';b'", "SELECT 2"]
    );
    assert_eq!(
        statements(r#"SELECT "a;b" FROM t; SELECT 2"#),
        [r#"SELECT "a;b" FROM t"#, "SELECT 2"]
    );
    assert_eq!(
        statements("SELECT $$a;b$$; SELECT $x$c;$$;d$x$; SELECT $1"),
        ["SELECT $$a;b$$", "SELECT $x$c;$$;d$x$", "SELECT $1"]
    );
    assert_eq!(
        statements("SELECT 1 -- a; comment\n; /* x; /* nested; */ y; */ SELECT 2"),
        [
            "SELECT 1 -- a; comment",
            "/* x; /* nested; */ y; */ SELECT 2"
        ]
    );
    assert_eq!(
        statements("-- only a comment; still\n ; /* and; this */"),
        Vec::<&str>::new()
    );
}
