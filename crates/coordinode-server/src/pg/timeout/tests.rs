use super::*;

fn limit(ms: u64) -> Option<StatementTimeout> {
    Some(StatementTimeout::Limit(Duration::from_millis(ms)))
}

fn set(local: bool, value: Option<StatementTimeout>) -> TimeoutCommand {
    TimeoutCommand::Set { local, value }
}

/// Every PostgreSQL spelling of setting, resetting and showing the timeout:
/// milliseconds unquoted, units quoted, zero for none, DEFAULT and RESET for
/// the server's; other statements are not this setting's.
#[test]
fn the_postgresql_spellings_of_statement_timeout_parse() {
    let ok = |text: &str| command(text).expect("a timeout command").expect("valid");
    assert_eq!(ok("SET statement_timeout TO 5000"), set(false, limit(5000)));
    assert_eq!(ok("set statement_timeout = 250"), set(false, limit(250)));
    assert_eq!(ok("SET statement_timeout=250"), set(false, limit(250)));
    assert_eq!(
        ok("SET SESSION statement_timeout TO '2s'"),
        set(false, limit(2000))
    );
    assert_eq!(
        ok("SET LOCAL statement_timeout TO '1min'"),
        set(true, limit(60_000))
    );
    assert_eq!(
        ok("SET statement_timeout TO '1.5s'"),
        set(false, limit(1500))
    );
    assert_eq!(
        ok("SET statement_timeout TO '2h'"),
        set(false, limit(7_200_000))
    );
    assert_eq!(
        ok("SET statement_timeout TO '1d'"),
        set(false, limit(86_400_000))
    );
    assert_eq!(
        ok("SET statement_timeout TO '1500us'"),
        set(false, limit(2))
    );
    assert_eq!(
        ok("SET statement_timeout TO 0"),
        set(false, Some(StatementTimeout::Unlimited))
    );
    assert_eq!(
        ok("SET statement_timeout TO '0'"),
        set(false, Some(StatementTimeout::Unlimited))
    );
    assert_eq!(ok("SET statement_timeout TO DEFAULT"), set(false, None));
    assert_eq!(ok("RESET statement_timeout"), TimeoutCommand::Reset);
    assert_eq!(ok("show STATEMENT_TIMEOUT"), TimeoutCommand::Show);

    assert!(command("SET extra_float_digits = 3").is_none());
    assert!(command("SHOW server_version").is_none());
    assert!(command("SELECT 1").is_none());
}

/// A value PostgreSQL refuses is refused here with its SQLSTATE: a negative
/// or too large one, an unknown or unquoted unit, a malformed SET.
#[test]
fn a_value_postgresql_refuses_is_refused() {
    let refused = |text: &str| {
        command(text)
            .expect("a timeout command")
            .expect_err("refused")
            .sqlstate
    };
    assert_eq!(refused("SET statement_timeout TO -1"), "22023");
    assert_eq!(refused("SET statement_timeout TO 3000000000"), "22023");
    assert_eq!(refused("SET statement_timeout TO '5 weeks'"), "22023");
    assert_eq!(refused("SET statement_timeout TO 5s"), "22023");
    assert_eq!(refused("SET statement_timeout TO 'x'"), "22023");
    assert_eq!(refused("SET statement_timeout 5"), "42601");
}

/// SHOW reports PostgreSQL's way: zero for none, else the largest unit that
/// divides the value.
#[test]
fn show_renders_in_the_largest_whole_unit() {
    assert_eq!(render(StatementTimeout::Unlimited), "0");
    let shown = |ms: u64| render(StatementTimeout::Limit(Duration::from_millis(ms)));
    assert_eq!(shown(60_000), "1min");
    assert_eq!(shown(1500), "1500ms");
    assert_eq!(shown(2000), "2s");
    assert_eq!(shown(7_200_000), "2h");
    assert_eq!(shown(86_400_000), "1d");
}
