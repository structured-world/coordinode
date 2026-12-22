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

/// The leading words of a statement are read past every comment before and
/// between them, and end at the first character no word holds; a comment left
/// open runs to the end, and text without words has none.
#[test]
fn the_leading_words_are_read_past_comments() {
    let words = |statement| leading_words(statement).collect::<Vec<_>>();
    assert_eq!(
        words("CREATE NAMESPACE tenant_c"),
        ["CREATE", "NAMESPACE", "tenant_c"]
    );
    assert_eq!(
        words("/* app; /* é */ */ -- by\n DROP/**/NAMESPACE\n-- это\nt;"),
        ["DROP", "NAMESPACE", "t"]
    );
    assert_eq!(words("INSERT INTO t(id)"), ["INSERT", "INTO", "t"]);
    assert_eq!(words("DELETE /* left open é"), ["DELETE"]);
    assert_eq!(words("DELETE -- to the end é"), ["DELETE"]);
    for none in ["", "  ", "/* only */", "(SELECT 1)", "/"] {
        assert_eq!(words(none), Vec::<&str>::new(), "{none:?}");
    }
}
