use super::*;

#[test]
fn defaults_match_documented_values() {
    let c = ServerConfig::default();
    assert_eq!(c.mode, "full");
    assert_eq!(c.node_id, 1);
    assert_eq!(c.max_request_size_mb, 16);
    assert_eq!(c.interactive_txn_idle_timeout_secs, 30);
    assert_eq!(c.interactive_txn_max_bytes, 256 * 1024 * 1024);
    assert_eq!(
        c.interactive_txn_timeout_outcome,
        TimeoutOutcomeSetting::Rollback
    );
    assert!(c.cache_size_mb.is_none());
    assert!(c.peers.is_empty());
}

/// Periodic checkpoints are off unless the operator schedules them: each one
/// keeps by hard link every table compaction has since replaced, so on a
/// store whose data is rewritten it holds close to a second copy of it.
#[test]
fn periodic_checkpoints_are_off_by_default() {
    assert!(!ServerConfig::default().checkpoint_enabled);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "node_id: 1\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert!(!c.checkpoint_enabled, "a file that does not name it");
}

/// MiB settings convert to bytes exactly, and a value whose byte count does
/// not fit is an error naming the key, not a silent `u64::MAX` cache.
#[test]
fn mib_settings_convert_to_bytes_or_name_the_key_that_overflows() {
    let c = ServerConfig {
        cache_size_mb: Some(64),
        write_buffer_mb: Some(8),
        max_request_size_mb: 16,
        maintenance_mb_per_sec: Some(40),
        ..ServerConfig::default()
    };
    let sizes = c.byte_sizes().expect("in-range sizes");
    assert_eq!(sizes.cache_bytes, Some(64 * 1024 * 1024));
    assert_eq!(sizes.write_buffer_bytes, Some(8 * 1024 * 1024));
    assert_eq!(sizes.max_request_bytes, 16 * 1024 * 1024);
    assert_eq!(sizes.maintenance_bytes_per_sec, Some(40 * 1024 * 1024));

    for (key, c) in [
        (
            "maintenance_mb_per_sec",
            ServerConfig {
                maintenance_mb_per_sec: Some(u64::MAX),
                ..ServerConfig::default()
            },
        ),
        (
            "cache_size_mb",
            ServerConfig {
                cache_size_mb: Some(u64::MAX),
                ..ServerConfig::default()
            },
        ),
        (
            "write_buffer_mb",
            ServerConfig {
                write_buffer_mb: Some(u64::MAX),
                ..ServerConfig::default()
            },
        ),
        (
            "max_request_size_mb",
            ServerConfig {
                max_request_size_mb: usize::MAX,
                ..ServerConfig::default()
            },
        ),
    ] {
        let err = c
            .byte_sizes()
            .expect_err("an overflowing size must be refused");
        assert!(err.to_string().contains(key), "{key}: {err}");
    }
}

#[test]
fn load_none_returns_defaults() {
    let c = ServerConfig::load(None).unwrap();
    assert_eq!(c.node_id, 1);
    assert_eq!(c.grpc_addr, "[::]:7080");
}

#[test]
fn partial_yaml_overlays_only_its_keys() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "node_id: 7\ngrpc_addr: \"0.0.0.0:9999\"\ninteractive_txn_idle_timeout_secs: 120\n\
         interactive_txn_timeout_outcome: commit\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    // Set keys come from the file.
    assert_eq!(c.node_id, 7);
    assert_eq!(c.grpc_addr, "0.0.0.0:9999");
    assert_eq!(c.interactive_txn_idle_timeout_secs, 120);
    assert_eq!(
        c.interactive_txn_timeout_outcome,
        TimeoutOutcomeSetting::Commit
    );
    // Unset keys keep defaults.
    assert_eq!(c.max_request_size_mb, 16);
    assert_eq!(c.ops_addr, "[::]:7084");
}

/// The membership-change wait is a config-file setting: unset it leaves the
/// node's default, set it carries the seconds given.
#[test]
fn membership_change_timeout_parses_from_the_config_file() {
    assert!(
        ServerConfig::default()
            .membership_change_timeout_secs
            .is_none()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "membership_change_timeout_secs: 90\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.membership_change_timeout_secs, Some(90));
}

/// The join settings are config-file settings: unset they leave the node's
/// defaults, set they carry the values given, and a zero timeout is refused.
#[test]
fn join_settings_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.join_readiness_lag_entries.is_none() && d.join_timeout_secs.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "join_readiness_lag_entries: 0\njoin_timeout_secs: 120\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.join_readiness_lag_entries, Some(0));
    assert_eq!(c.join_timeout_secs.map(|v| v.get()), Some(120));

    std::fs::write(&path, "join_timeout_secs: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// How long a node alone is waited for at its start is a config-file setting:
/// unset it leaves the member's default, set it reaches the member's options,
/// and zero is refused.
#[test]
fn sole_voter_ready_timeout_parses_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.sole_voter_ready_timeout_secs.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "sole_voter_ready_timeout_secs: 45\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.sole_voter_ready_timeout_secs.map(|v| v.get()), Some(45));

    std::fs::write(&path, "sole_voter_ready_timeout_secs: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The election settings: unset they give the rack profile and an ordinary
/// member; a profile and a single replaced value combine; timing that would
/// let a healthy group keep electing is refused when it is resolved.
#[test]
fn election_settings_parse_and_resolve_from_the_config_file() {
    use coordinode_raft::cluster::{ElectionPreference, ElectionTiming};
    use std::time::Duration;

    let d = ServerConfig::default();
    assert_eq!(d.election_timing().unwrap(), ElectionTiming::RACK);
    assert_eq!(d.election_preference(), ElectionPreference::Ordinary);

    let parse = |text: &str| serde_saphyr::from_str::<ServerConfig>(text).unwrap();
    let fleet = parse("election_profile: personal_fleet\nelection_preference: last\n");
    assert_eq!(
        fleet.election_timing().unwrap(),
        ElectionTiming::PERSONAL_FLEET
    );
    assert_eq!(fleet.election_preference(), ElectionPreference::Last);

    let tuned = parse("election_profile: personal_fleet\nelection_heartbeat_ms: 1000\n");
    let timing = tuned.election_timing().unwrap();
    assert_eq!(timing.heartbeat(), Duration::from_secs(1));
    assert_eq!(
        timing.election_min(),
        ElectionTiming::PERSONAL_FLEET.election_min(),
        "the values not replaced stay the profile's"
    );

    for refused in [
        // The heartbeat is not below the shortest election timeout.
        "election_heartbeat_ms: 400\n",
        // The election window is empty.
        "election_timeout_min_ms: 600\nelection_timeout_max_ms: 300\n",
    ] {
        assert!(
            parse(refused).election_timing().is_err(),
            "{refused:?} is refused"
        );
    }
    assert!(
        serde_saphyr::from_str::<ServerConfig>("election_heartbeat_ms: 0\n").is_err(),
        "a zero heartbeat is refused"
    );
}

/// The Raft snapshot triggers are config-file settings: unset they leave the
/// node's defaults, set they carry the values given, and a zero, which would
/// snapshot on every entry, byte or moment, is refused.
#[test]
fn raft_snapshot_settings_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(
        d.raft_snapshot_entries.is_none()
            && d.raft_snapshot_log_bytes.is_none()
            && d.raft_snapshot_min_interval_secs.is_none()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "raft_snapshot_entries: 500000\nraft_snapshot_log_bytes: 1073741824\nraft_snapshot_min_interval_secs: 300\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.raft_snapshot_entries.map(|v| v.get()), Some(500_000));
    assert_eq!(
        c.raft_snapshot_log_bytes.map(|v| v.get()),
        Some(1_073_741_824)
    );
    assert_eq!(
        c.raft_snapshot_min_interval_secs.map(|v| v.get()),
        Some(300)
    );

    for zero in [
        "raft_snapshot_entries: 0\n",
        "raft_snapshot_log_bytes: 0\n",
        "raft_snapshot_min_interval_secs: 0\n",
    ] {
        std::fs::write(&path, zero).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "{zero:?} is refused"
        );
    }
}

/// The bounds on running commands and on routed answers: unset they leave
/// the member's defaults, set they carry the values given, and a zero, which
/// would refuse every command or stall every routed answer, is refused.
#[test]
fn command_limits_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(
        d.commands_max.is_none()
            && d.session_commands_max.is_none()
            && d.routed_frames_ahead.is_none()
            && d.routed_row_batch_bytes.is_none()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "commands_max: 64\nsession_commands_max: 16\nrouted_frames_ahead: 8\nrouted_row_batch_bytes: 65536\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.commands_max.map(|v| v.get()), Some(64));
    assert_eq!(c.session_commands_max.map(|v| v.get()), Some(16));
    assert_eq!(c.routed_frames_ahead.map(|v| v.get()), Some(8));
    assert_eq!(c.routed_row_batch_bytes.map(|v| v.get()), Some(65_536));
    assert!(c.waiting_commands_max.is_none(), "unset, the default holds");

    // Zero waiting places is a real choice: every command past the slots is
    // refused at once, as before waiting existed.
    for (text, waiting) in [
        ("waiting_commands_max: 2048\n", 2048),
        ("waiting_commands_max: 0\n", 0),
    ] {
        std::fs::write(&path, text).unwrap();
        let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
        assert_eq!(c.waiting_commands_max, Some(waiting), "{text:?}");
    }

    for zero in [
        "commands_max: 0\n",
        "session_commands_max: 0\n",
        "routed_frames_ahead: 0\n",
        "routed_row_batch_bytes: 0\n",
    ] {
        std::fs::write(&path, zero).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "{zero:?} is refused"
        );
    }
}

/// The planner-statistics reuse window is a config-file setting: unset it
/// leaves the database default, set it carries the seconds given.
#[test]
fn planner_stats_ttl_parses_from_the_config_file() {
    assert!(ServerConfig::default().planner_stats_ttl_secs.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "planner_stats_ttl_secs: 5\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.planner_stats_ttl_secs, Some(5));
}

/// The index feed capacity is a config-file setting carried into the storage
/// configuration: unset it keeps the engine default.
#[test]
fn index_feed_capacity_reaches_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let default = ServerConfig {
        data_dir: dir.path().to_str().unwrap().into(),
        ..ServerConfig::default()
    };
    assert_eq!(
        default
            .resolve_storage_config()
            .expect("valid topology")
            .index_feed_capacity,
        16_384
    );
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "index_feed_capacity: 4096\n").unwrap();
    let mut c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    c.data_dir = dir.path().to_str().unwrap().into();
    assert_eq!(
        c.resolve_storage_config()
            .expect("valid topology")
            .index_feed_capacity,
        4096
    );
}

/// The text index worker's step and retry interval are config-file settings
/// carried into the storage configuration: unset they keep the engine
/// defaults, and zero is refused, as a step of none or a retry without a
/// pause would never advance or would spin.
#[test]
fn text_index_worker_settings_reach_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let default = ServerConfig {
        data_dir: dir.path().to_str().unwrap().into(),
        ..ServerConfig::default()
    };
    let storage = default.resolve_storage_config().expect("valid topology");
    assert_eq!(
        (storage.text_index_batch, storage.text_index_retry_ms),
        (256, 1_000)
    );
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "text_index_batch: 32\ntext_index_retry_ms: 250\n").unwrap();
    let mut c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    c.data_dir = dir.path().to_str().unwrap().into();
    let storage = c.resolve_storage_config().expect("valid topology");
    assert_eq!(
        (storage.text_index_batch, storage.text_index_retry_ms),
        (32, 250)
    );

    for zero in ["text_index_batch: 0\n", "text_index_retry_ms: 0\n"] {
        std::fs::write(&path, zero).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "{zero}"
        );
    }
}

/// Copies of temporal node states are on by default and off when the
/// config file says so.
#[test]
fn temporal_node_copies_setting_reaches_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let default = ServerConfig {
        data_dir: dir.path().to_str().unwrap().into(),
        ..ServerConfig::default()
    };
    let storage = default.resolve_storage_config().expect("valid topology");
    assert!(storage.temporal_node_copies);

    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "temporal_node_copies: false\n").unwrap();
    let mut c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    c.data_dir = dir.path().to_str().unwrap().into();
    let storage = c.resolve_storage_config().expect("valid topology");
    assert!(!storage.temporal_node_copies);
}

/// The free-space monitor's interval reaches the storage configuration:
/// unset it keeps the 10 s default, set it carries the ms given, and zero
/// is refused, as a monitor that never sleeps would spin.
#[test]
fn free_space_check_interval_reaches_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let default = ServerConfig {
        data_dir: dir.path().to_str().unwrap().into(),
        ..ServerConfig::default()
    };
    let storage = default.resolve_storage_config().expect("valid topology");
    assert_eq!(storage.free_space_check_ms, 10_000);
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "free_space_check_ms: 2500\n").unwrap();
    let mut c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    c.data_dir = dir.path().to_str().unwrap().into();
    let storage = c.resolve_storage_config().expect("valid topology");
    assert_eq!(storage.free_space_check_ms, 2_500);
    std::fs::write(&path, "free_space_check_ms: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The slow-statement bound is a config-file setting: unset it leaves the
/// built-in 100 ms, set it carries the milliseconds given, 0 included.
#[test]
fn slow_query_bound_parses_from_the_config_file() {
    assert!(ServerConfig::default().slow_query_ms.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "slow_query_ms: 0\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.slow_query_ms, Some(0));
}

/// The default bound on waiting for a building vector index is a config-file
/// setting: unset it leaves the database default, set it carries the
/// milliseconds given.
#[test]
fn vector_build_wait_parses_from_the_config_file() {
    assert!(ServerConfig::default().vector_build_wait_ms.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "vector_build_wait_ms: 1500\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.vector_build_wait_ms, Some(1500));
}

/// The statement memory limit is unset by default (the engine's 256 MiB) and
/// read from the config file in MiB.
#[test]
fn query_memory_limit_parses_from_the_config_file() {
    assert!(ServerConfig::default().query_memory_limit_mb.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "query_memory_limit_mb: 1024\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.query_memory_limit_mb, Some(1024));
}

/// The statement defaults: a file that names none keeps the built-in local
/// read from the leader and the majority journaled write.
#[test]
fn statement_defaults_are_the_builtins_when_unset() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_raft::read_fence::ReadPreference;

    let d = ServerConfig::default().statement_defaults();
    assert_eq!(d.read_concern, ReadConcernLevel::Local);
    assert_eq!(d.read_preference, ReadPreference::Primary);
    assert_eq!(d.write_concern, WriteConcern::majority());
}

/// `statement_timeout_ms` parses into the statement default: a value is that
/// many milliseconds, 0 no limit, and a file that leaves it out keeps the
/// built-in finite minute.
#[test]
fn statement_timeout_parses_with_zero_as_no_limit_and_a_finite_default() {
    use coordinode_core::txn::command::StatementTimeout;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    let timeout = |text: &str| {
        std::fs::write(&path, text).unwrap();
        ServerConfig::load(Some(path.to_str().unwrap()))
            .unwrap()
            .statement_defaults()
            .statement_timeout
    };
    assert_eq!(
        timeout("statement_timeout_ms: 1500\n"),
        StatementTimeout::Limit(std::time::Duration::from_millis(1500))
    );
    assert_eq!(
        timeout("statement_timeout_ms: 0\n"),
        StatementTimeout::Unlimited
    );
    assert_eq!(
        timeout("default_read_concern: local\n"),
        StatementTimeout::Limit(std::time::Duration::from_secs(60))
    );
}

/// Every statement default parses from the file, each key on its own: the
/// write concern's unnamed fields keep their built-in values.
#[test]
fn statement_defaults_parse_from_the_config_file() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;
    use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};
    use coordinode_raft::read_fence::ReadPreference;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "default_read_concern: majority\n\
         default_read_preference: secondary_preferred\n\
         default_write_concern:\n  w: 2\n  timeout_ms: 500\n",
    )
    .unwrap();
    let d = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .statement_defaults();
    assert_eq!(d.read_concern, ReadConcernLevel::Majority);
    assert_eq!(d.read_preference, ReadPreference::SecondaryPreferred);
    assert_eq!(
        d.write_concern,
        WriteConcern {
            w: WriteAck::Acks(2),
            journal: Journal::Journal,
            timeout_ms: 500,
        }
    );

    std::fs::write(
        &path,
        "default_write_concern: { w: majority, journal: journal }\n",
    )
    .unwrap();
    let d = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .statement_defaults();
    assert_eq!(d.write_concern, WriteConcern::majority());

    std::fs::write(&path, "default_write_concern: { w: 1, journal: memory }\n").unwrap();
    let d = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .statement_defaults();
    assert_eq!(d.write_concern, WriteConcern::memory());
}

/// A default the engine cannot honour fails the load, naming the key, rather
/// than failing every write that later relies on it; so does a level the
/// server does not know.
#[test]
fn statement_defaults_refuse_what_the_engine_cannot_honour() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    for (yaml, needle) in [
        (
            "default_write_concern: { w: majority, journal: memory }\n",
            "default_write_concern",
        ),
        ("default_read_concern: eventual\n", "eventual"),
        ("default_read_preference: fastest\n", "fastest"),
        ("default_write_concern: { w: 1, fsync: true }\n", "fsync"),
    ] {
        std::fs::write(&path, yaml).unwrap();
        let err = ServerConfig::load(Some(path.to_str().unwrap()))
            .expect_err(yaml)
            .to_string();
        assert!(err.contains(needle), "{yaml}: {err}");
    }
}

/// The vector indexes' retired-memory budget is a config-file setting: unset
/// it leaves the index default, set it carries the bytes given.
#[test]
fn vector_retired_bytes_budget_parses_from_the_config_file() {
    assert!(
        ServerConfig::default()
            .vector_retired_bytes_budget
            .is_none()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "vector_retired_bytes_budget: 67108864\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.vector_retired_bytes_budget, Some(64 << 20));
}

/// The index build knobs are config-file settings: unset they leave the
/// engine defaults; zero builds at once is refused at parse, since no build
/// would ever start.
#[test]
fn index_build_settings_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.index_build_max_running.is_none());
    assert!(d.index_build_older_transactions_wait_secs.is_none());
    assert!(d.index_build_unique_read_limit.is_none());
    assert!(d.index_build_statement_wait_secs.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "index_build_max_running: 4\nindex_build_older_transactions_wait_secs: 300\n\
         index_build_unique_read_limit: 5000\nindex_build_statement_wait_secs: 0\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.index_build_max_running.map(|v| v.get()), Some(4));
    assert_eq!(c.index_build_older_transactions_wait_secs, Some(300));
    assert_eq!(c.index_build_unique_read_limit, Some(5000));
    // Zero is a valid wait: return as soon as the build is admitted.
    assert_eq!(c.index_build_statement_wait_secs, Some(0));

    std::fs::write(&path, "index_build_max_running: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The index check knobs are config-file settings: unset they leave the
/// engine defaults; an interval of zero is valid (periodic checks off), a
/// repair batch of zero is refused, since a check would never repair, and so
/// is a memory of zero, which could hold no expected entry.
#[test]
fn index_check_settings_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.index_check_interval_secs.is_none());
    assert!(d.index_check_repair_batch.is_none());
    assert!(d.index_check_memory_mb.is_none());
    assert!(d.index_check_max_repairs.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "index_check_interval_secs: 0\nindex_check_repair_batch: 64\n\
         index_check_memory_mb: 16\nindex_check_max_repairs: 7\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.index_check_interval_secs, Some(0));
    assert_eq!(c.index_check_repair_batch.map(|v| v.get()), Some(64));
    assert_eq!(c.index_check_memory_mb.map(|v| v.get()), Some(16));
    assert_eq!(c.index_check_max_repairs, Some(7));

    std::fs::write(&path, "index_check_repair_batch: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
    std::fs::write(&path, "index_check_memory_mb: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The pages of an implication change's placement and fold are config-file
/// settings: unset they leave the engine defaults, and zero is refused, as
/// a page of none would never advance.
#[test]
fn implication_pages_parse_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.index_implication_page.is_none());
    assert!(d.index_fold_page.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "index_implication_page: 3\nindex_fold_page: 5\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.index_implication_page.map(|v| v.get()), Some(3));
    assert_eq!(c.index_fold_page.map(|v| v.get()), Some(5));

    for zero in ["index_implication_page: 0\n", "index_fold_page: 0\n"] {
        std::fs::write(&path, zero).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "{zero}"
        );
    }
}

/// The auto-commit re-execution budget is a config-file setting with the
/// engine's defaults; zero attempts is refused at parse, since a statement
/// must run at least once.
#[test]
fn autocommit_retry_parses_from_the_config_file() {
    let d = ServerConfig::default();
    assert_eq!(d.autocommit_retry_attempts.get(), 6);
    assert_eq!(d.autocommit_retry_backoff_ms, 2);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "autocommit_retry_attempts: 1\nautocommit_retry_backoff_ms: 10\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.autocommit_retry_attempts.get(), 1);
    assert_eq!(c.autocommit_retry_backoff_ms, 10);

    std::fs::write(&path, "autocommit_retry_attempts: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The client operation admission window is a config-file setting with the
/// engine's default; zero is refused at parse, since a window of nothing
/// would refuse every bound write.
#[test]
fn operation_admission_window_parses_from_the_config_file() {
    assert_eq!(
        ServerConfig::default().operation_admission_window.get(),
        65_536
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "operation_admission_window: 128\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.operation_admission_window.get(), 128);

    std::fs::write(&path, "operation_admission_window: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// The change-stream pacing is a config-file setting; a zero batch, which
/// never reads, is refused at parse.
#[test]
fn cdc_stream_pacing_parses_from_the_config_file() {
    let d = ServerConfig::default();
    assert!(d.cdc_batch_size.is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "cdc_batch_size: 64\n").unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.cdc_batch_size.map(|v| v.get()), Some(64));

    std::fs::write(&path, "cdc_batch_size: 0\n").unwrap();
    assert!(
        ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
        "accepted a zero batch"
    );
}

#[test]
fn cli_overrides_beat_the_config_file() {
    // The CLI carries only bootstrap-critical knobs now; a fine tunable
    // (interactive_txn_idle_timeout_secs) is config-file-only and is unaffected
    // by CLI parsing.
    let mut c = ServerConfig {
        node_id: 7,
        nofile: Some(1024),
        interactive_txn_idle_timeout_secs: 120,
        ..ServerConfig::default()
    };
    let cli = CliOverrides {
        // CLI sets node_id → wins; nofile left None → file value stands.
        node_id: Some(99),
        ..CliOverrides::default()
    };
    c.apply_overrides(&cli);
    assert_eq!(c.node_id, 99, "CLI overrides the file value");
    assert_eq!(c.nofile, Some(1024), "unset CLI keeps file/default");
    assert_eq!(
        c.interactive_txn_idle_timeout_secs, 120,
        "config-file-only tunable is untouched by the CLI"
    );
}

/// The client access is chosen on the command line as in the file, and the
/// command line wins; leaving it out keeps the file's choice, and a file that
/// chose none stays unchosen (the start then refuses). A value that names no
/// access is refused, never read as trusted.
#[test]
fn client_access_is_chosen_on_the_command_line_or_in_the_file() {
    let mut chosen_in_file = ServerConfig {
        client_access: Some(ClientAccessSetting::Principals),
        ..ServerConfig::default()
    };
    chosen_in_file.apply_overrides(&CliOverrides::default());
    assert_eq!(
        chosen_in_file.client_access,
        Some(ClientAccessSetting::Principals)
    );

    let mut unchosen = ServerConfig::default();
    unchosen.apply_overrides(&CliOverrides::default());
    assert_eq!(unchosen.client_access, None);

    unchosen.apply_overrides(&CliOverrides {
        client_access: Some("trusted".parse().expect("a value")),
        ..CliOverrides::default()
    });
    assert_eq!(unchosen.client_access, Some(ClientAccessSetting::Trusted));

    assert!("trust".parse::<ClientAccessSetting>().is_err());
    assert!("".parse::<ClientAccessSetting>().is_err());
}

#[test]
fn unknown_key_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "not_a_real_knob: 1\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

#[test]
fn malformed_yaml_is_an_error_not_silent_default() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "node_id: \"not a number\"\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

// ── Storage topology ────────────────────────────────────────────────

#[test]
fn default_storage_desugars_to_single_endpoint_at_data_dir() {
    let c = ServerConfig {
        data_dir: "/var/lib/coordinode/data".to_string(),
        ..ServerConfig::default()
    };
    assert!(
        c.storage.endpoints.is_empty(),
        "default has no explicit list"
    );
    let eps = c.storage_endpoints();
    assert_eq!(eps.len(), 1, "desugar yields exactly one endpoint");
    assert_eq!(eps[0].id, "default");
    assert_eq!(eps[0].path.to_str().unwrap(), "/var/lib/coordinode/data");
    assert_eq!(eps[0].media, Media::Hdd);
    assert_eq!(eps[0].durability, Durability::Durable);
    assert_eq!(eps[0].tier, Tier::Warm);
}

#[test]
fn explicit_multi_endpoint_topology_parses_from_yaml() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "data_dir: /var/lib/coordinode/data\n\
             storage:\n\
             \x20 endpoints:\n\
             \x20   - id: nvme-hot\n\
             \x20     path: /mnt/nvme0\n\
             \x20     media: nvme\n\
             \x20     durability: durable\n\
             \x20     tier: hot\n\
             \x20   - id: hdd-cold\n\
             \x20     path: /mnt/hdd0\n\
             \x20     media: hdd\n\
             \x20     durability: degraded\n\
             \x20     tier: cold\n\
             \x20     page_ecc: force_on\n\
             \x20     capacity_bytes: 16000000000000\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let eps = c.storage_endpoints();
    assert_eq!(eps.len(), 2, "both endpoints parsed");
    assert_eq!(eps[0].id, "nvme-hot");
    assert_eq!(eps[0].media, Media::Nvme);
    assert_eq!(eps[0].tier, Tier::Hot);
    // Omitted capacity/hard_limit default to 0 (untracked / no limit).
    assert_eq!(eps[0].capacity_bytes, 0);
    assert_eq!(eps[0].hard_limit_bytes, 0);
    assert_eq!(eps[1].id, "hdd-cold");
    assert_eq!(eps[1].durability, Durability::Degraded);
    assert_eq!(eps[1].capacity_bytes, 16_000_000_000_000);
    assert_eq!(eps[1].recovery_reserve_bytes, None);
}

/// The total owned-footprint ceiling and the recovery reserve inside it are
/// read from the endpoint block; a reserve set without a limit to hold it,
/// or larger than the limit, refuses the configuration by name.
#[test]
fn hard_limit_and_recovery_reserve_parse_and_validate() {
    let dir = tempfile::tempdir().unwrap();
    let load = |endpoint: &str| {
        let path = dir.path().join("c.yaml");
        std::fs::write(
            &path,
            format!(
                "data_dir: /var/lib/coordinode/data\n\
                 storage:\n\
                 \x20 endpoints:\n\
                 \x20   - id: capped\n\
                 \x20     path: /mnt/capped\n\
                 \x20     media: ssd\n\
                 \x20     durability: durable\n\
                 \x20     tier: warm\n\
                 {endpoint}"
            ),
        )
        .unwrap();
        ServerConfig::load(Some(path.to_str().unwrap()))
            .unwrap()
            .resolve_storage_config()
    };

    let storage = load(
        "\x20     hard_limit_bytes: 1073741824\n\
         \x20     recovery_reserve_bytes: 134217728\n",
    )
    .expect("a reserve inside the limit");
    assert_eq!(storage.endpoints[0].hard_limit_bytes, 1 << 30);
    assert_eq!(storage.endpoints[0].recovery_reserve(), 128 << 20);

    let storage = load("\x20     hard_limit_bytes: 1073741824\n").expect("a limit alone");
    assert_eq!(
        storage.endpoints[0].recovery_reserve(),
        (1 << 30) / 16,
        "the default reserve is a sixteenth of the limit"
    );

    for endpoint in [
        "\x20     recovery_reserve_bytes: 1024\n",
        "\x20     hard_limit_bytes: 8388608\n\
         \x20     recovery_reserve_bytes: 16777216\n",
    ] {
        assert!(
            matches!(
                load(endpoint),
                Err(EndpointConfigError::ReserveOutsideLimit { .. })
            ),
            "{endpoint}"
        );
    }

    // A limit too small for the engine's own structures is refused by name.
    assert!(matches!(
        load("\x20     hard_limit_bytes: 4096\n"),
        Err(EndpointConfigError::HardLimitBelowMinimum { minimum, .. })
            if minimum == coordinode_storage::engine::config::MIN_HARD_LIMIT_BYTES
    ));
}

#[test]
fn cli_data_flag_overrides_file_topology() {
    // File declares a two-endpoint topology...
    let mut c = ServerConfig {
        storage: StorageTopology {
            endpoints: vec![
                EndpointConfig::new("a", "/mnt/a", Media::Nvme, Durability::Durable, Tier::Hot),
                EndpointConfig::new("b", "/mnt/b", Media::Hdd, Durability::Durable, Tier::Cold),
            ],
            ..StorageTopology::default()
        },
        ..ServerConfig::default()
    };
    // ...but the operator passes --data on the CLI for a one-off.
    c.apply_overrides(&CliOverrides {
        data_dir: Some("/tmp/oneoff".to_string()),
        ..CliOverrides::default()
    });
    assert!(
        c.storage.endpoints.is_empty(),
        "CLI --data collapses the file topology"
    );
    let eps = c.storage_endpoints();
    assert_eq!(eps.len(), 1);
    assert_eq!(eps[0].path.to_str().unwrap(), "/tmp/oneoff");
}

#[test]
fn unknown_endpoint_key_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "storage:\n\
             \x20 endpoints:\n\
             \x20   - id: ep0\n\
             \x20     path: /mnt/ep0\n\
             \x20     media: ssd\n\
             \x20     durability: durable\n\
             \x20     tier: warm\n\
             \x20     typo_field: 1\n",
    )
    .unwrap();
    assert!(
        ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
        "a typo in an endpoint key must fail loud"
    );
}

#[test]
fn page_ecc_requested_tracks_endpoint_policy() {
    // Auto + durable → off.
    let durable = ServerConfig {
        storage: StorageTopology {
            endpoints: vec![EndpointConfig::new(
                "d",
                "/mnt/d",
                Media::Ssd,
                Durability::Durable,
                Tier::Warm,
            )],
            ..StorageTopology::default()
        },
        ..ServerConfig::default()
    };
    assert!(!durable.page_ecc_requested());

    // Auto + degraded → on.
    let degraded = ServerConfig {
        storage: StorageTopology {
            endpoints: vec![EndpointConfig::new(
                "g",
                "/mnt/g",
                Media::Ssd,
                Durability::Degraded,
                Tier::Warm,
            )],
            ..StorageTopology::default()
        },
        ..ServerConfig::default()
    };
    assert!(degraded.page_ecc_requested());
}

#[test]
fn packaged_conf_parses_against_current_schema() {
    // The shipped /etc/coordinode/coordinode.conf must stay valid against
    // ServerConfig (deny_unknown_fields): a key removed here but left in the
    // packaged file, or vice versa, is a release regression. Resolve the
    // file relative to this crate's manifest dir.
    let conf =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/coordinode.conf");
    let c = ServerConfig::load(Some(conf.to_str().unwrap()))
        .expect("packaged coordinode.conf must parse against ServerConfig");
    // It ships the single-endpoint default (storage.endpoints empty).
    assert!(c.storage.endpoints.is_empty());
    assert_eq!(c.storage_endpoints().len(), 1);
    // It chooses no client access: the operator does, and a package never
    // ships full trust on whatever address it is installed to listen on.
    assert!(c.client_access.is_none(), "{:?}", c.client_access);
    assert!(c.api_keys.is_empty());
}

/// The node identity section of a joining member parses whole; one with an
/// unknown key, or without its certificate, is refused at load rather than
/// at the first peer connection.
#[test]
fn node_identity_parses_and_is_strict() {
    let parse = |text: &str| serde_saphyr::from_str::<ServerConfig>(text);
    let c = parse(
        "node_identity:\n  cert: /id/node.crt\n  key: /id/node.key\n  trust_bundles:\n    \
         prod.example: /id/bundle.pem\n  deployment: \"00112233445566778899aabbccddeeff\"\n  \
         enroll_from:\n    - addr: node1:7080\n      identity: spiffe://prod.example/db/1\n",
    )
    .expect("parse");
    let identity = c.node_identity.expect("a node identity");
    assert_eq!(identity.cert, "/id/node.crt");
    assert_eq!(identity.key, "/id/node.key");
    assert_eq!(
        identity
            .trust_bundles
            .get("prod.example")
            .map(String::as_str),
        Some("/id/bundle.pem")
    );
    assert_eq!(
        identity.deployment.as_deref(),
        Some("00112233445566778899aabbccddeeff")
    );
    assert_eq!(
        identity.enroll_from,
        vec![PeerEntry {
            addr: "node1:7080".to_owned(),
            identity: "spiffe://prod.example/db/1".to_owned(),
        }]
    );

    // The first member names neither a deployment nor members to enroll from.
    let founder =
        parse("node_identity:\n  cert: /c\n  key: /k\n  trust_bundles:\n    td.test: /b\n")
            .expect("parse")
            .node_identity
            .expect("a node identity");
    assert!(founder.deployment.is_none() && founder.enroll_from.is_empty());

    assert!(parse("node_identity:\n  key: /k\n  trust_bundles: {}\n").is_err());
    assert!(
        parse("node_identity:\n  cert: /c\n  key: /k\n  trust_bundles: {}\n  ca: /x\n").is_err()
    );
    assert!(ServerConfig::default().node_identity.is_none());
}

/// The inter-node bounds are config-file settings: unset they are the
/// channel's built-in ones, set they carry the values given, and a zero,
/// which would fail every dial, call or handshake, is refused.
#[test]
fn peer_timeouts_parse_from_the_config_file() {
    let defaults = coordinode_wire::peer::PeerTimeouts::default();
    assert_eq!(ServerConfig::default().peer_timeouts(), defaults);
    let parse = |text: &str| serde_saphyr::from_str::<ServerConfig>(text);
    let c =
        parse("peer_connect_timeout_ms: 1500\npeer_handshake_timeout_ms: 2500\n").expect("parse");
    assert_eq!(
        c.peer_timeouts(),
        coordinode_wire::peer::PeerTimeouts {
            connect: std::time::Duration::from_millis(1500),
            call: defaults.call,
            handshake: std::time::Duration::from_millis(2500),
            keepalive: defaults.keepalive,
        }
    );
    let c = parse("peer_call_timeout_ms: 120000\n").expect("parse");
    assert_eq!(c.peer_timeouts().call, std::time::Duration::from_secs(120));
    let c = parse("tcp_keepalive_idle_secs: 60\ntcp_keepalive_interval_secs: 5\n").expect("parse");
    assert_eq!(
        c.peer_timeouts().keepalive,
        coordinode_wire::peer::Keepalive {
            idle: std::time::Duration::from_secs(60),
            interval: std::time::Duration::from_secs(5),
        }
    );
    let c = parse("shutdown_grace_secs: 30\n").expect("parse");
    assert_eq!(c.shutdown_grace_secs.map(|s| s.get()), Some(30));
    for key in [
        "peer_connect_timeout_ms",
        "peer_call_timeout_ms",
        "peer_handshake_timeout_ms",
        "tcp_keepalive_idle_secs",
        "tcp_keepalive_interval_secs",
        "shutdown_grace_secs",
    ] {
        assert!(parse(&format!("{key}: 0\n")).is_err(), "{key} = 0");
    }
}

#[test]
fn resolve_storage_config_carries_endpoints() {
    let c = ServerConfig {
        storage: StorageTopology {
            endpoints: vec![
                EndpointConfig::new("a", "/mnt/a", Media::Nvme, Durability::Durable, Tier::Hot),
                EndpointConfig::new("b", "/mnt/b", Media::Hdd, Durability::Durable, Tier::Cold),
            ],
            ..StorageTopology::default()
        },
        ..ServerConfig::default()
    };
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.endpoints.len(), 2);
    assert_eq!(sc.endpoints[0].id, "a");
    assert_eq!(sc.endpoints[1].id, "b");
}

/// An endpoint topology the engine cannot run on comes from the operator's
/// file, so it is reported as a configuration error, never a panic.
#[test]
fn an_unusable_endpoint_topology_is_an_error_not_a_panic() {
    let volatile_only = ServerConfig {
        storage: StorageTopology {
            endpoints: vec![EndpointConfig::new(
                "ram",
                "/mnt/ram",
                Media::Nvme,
                Durability::Volatile,
                Tier::Hot,
            )],
            ..StorageTopology::default()
        },
        ..ServerConfig::default()
    };
    let outcome = std::panic::catch_unwind(|| volatile_only.resolve_storage_config());
    assert!(
        matches!(outcome, Ok(Err(EndpointConfigError::NoOplogEndpoint))),
        "a volatile-only topology must be a NoOplogEndpoint error, got {outcome:?}"
    );
}

#[test]
fn trigger_dispatch_defaults_when_unset() {
    let c = ServerConfig::default();
    let d = c.trigger_dispatch_config();
    assert_eq!(d.max_cascade_depth, 10);
    assert_eq!(d.default_retry_attempts, 3);
    assert_eq!(d.default_backoff_ms, 1000);
    assert_eq!(
        c.trigger_dispatch_interval(),
        std::time::Duration::from_millis(1000)
    );
}

#[test]
fn trigger_dispatch_knobs_parse_from_config_file_only() {
    // Config-file keys (no CLI flag) deserialize and resolve into the dispatch
    // config; unset keys keep the built-in defaults.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "trigger_max_cascade_depth: 4\n\
         trigger_default_backoff_ms: 250\n\
         trigger_dispatch_interval_ms: 200\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let d = c.trigger_dispatch_config();
    assert_eq!(d.max_cascade_depth, 4);
    assert_eq!(d.default_backoff_ms, 250);
    assert_eq!(d.default_retry_attempts, 3, "unset knob keeps the default");
    assert_eq!(
        c.trigger_dispatch_interval(),
        std::time::Duration::from_millis(200)
    );
}

/// The namespace session bounds come from the file, each unset one at its
/// default, and a bound of no open session is refused at load.
#[test]
fn namespace_session_limits_parse_from_the_file() {
    use coordinode_embed::replication::SessionLimits;
    assert_eq!(
        ServerConfig::default().namespace_session_limits(),
        SessionLimits::default()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "namespace_idle_close_secs: 30\nmax_open_namespaces: 16\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(
        c.namespace_session_limits(),
        SessionLimits {
            idle_close: std::time::Duration::from_secs(30),
            max_open: 16,
        }
    );
    std::fs::write(&path, "max_open_namespaces: 0\n").unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// With no blob collection keys in the file, the collector runs under its
/// built-in policy.
#[test]
fn blob_gc_policy_defaults_when_unset() {
    assert_eq!(
        ServerConfig::default().blob_gc_policy(),
        coordinode_embed::db::GcPolicy::default()
    );
}

/// Blob collection keys come from the config file; each one set replaces
/// its default and the rest keep theirs, and a zero where none is allowed is
/// refused rather than read as "never".
#[test]
fn blob_gc_knobs_parse_from_config_file_only() {
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "blob_gc_grace_secs: 7200\n\
         blob_gc_upload_expiry_secs: 600\n\
         blob_gc_batch: 64\n\
         blob_gc_reconcile_interval_secs: 3600\n\
         blob_gc_compact_after_mb: 16\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let policy = c.blob_gc_policy();
    let d = coordinode_embed::db::GcPolicy::default();
    assert_eq!(policy.grace, Duration::from_secs(7200));
    assert_eq!(policy.upload_expiry, Duration::from_secs(600));
    assert_eq!(policy.batch, 64);
    assert_eq!(policy.reconcile_every, Duration::from_secs(3600));
    assert_eq!(policy.compact_after_bytes, 16 << 20);
    assert_eq!(policy.reconcile_max_contents, d.reconcile_max_contents);
    assert_eq!(policy.retry_interval, d.retry_interval);
    assert_eq!(policy.compact_after, d.compact_after);

    let zero = dir.path().join("zero.yaml");
    std::fs::write(&zero, "blob_gc_batch: 0\n").unwrap();
    assert!(
        ServerConfig::load(Some(zero.to_str().unwrap())).is_err(),
        "a pass that takes nothing would never collect"
    );
}

#[test]
fn extension_settings_survive_the_unknown_key_check() {
    // Keys the base server does not know are rejected, which is what makes a
    // typo visible. An extension's own settings must still get through, so
    // they live under `extensions` and are carried verbatim.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "node_id: 7\n\
         extensions:\n\
         \x20 pitr:\n\
         \x20   enabled: true\n\
         \x20   interval_secs: 900\n",
    )
    .unwrap();

    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(c.node_id, 7);

    let pitr = c.extensions.get("pitr").expect("extension key preserved");
    assert_eq!(pitr.get("enabled").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        pitr.get("interval_secs").and_then(|v| v.as_u64()),
        Some(900)
    );

    // The same key outside the table is still a typo, not a setting.
    let stray = dir.path().join("stray.yaml");
    std::fs::write(&stray, "pitr:\n  enabled: true\n").unwrap();
    assert!(ServerConfig::load(Some(stray.to_str().unwrap())).is_err());
}

/// The maintenance budget's keys parse from the file, and an unset budget
/// leaves the engine unthrottled.
#[test]
fn the_maintenance_budget_parses_and_reaches_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "maintenance_mb_per_sec: 100\nmaintenance_backoff_ms: 15\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(
        c.byte_sizes().expect("sizes").maintenance_bytes_per_sec,
        Some(100 * 1024 * 1024)
    );
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.maintenance_backoff_ms, 15);

    let unset = ServerConfig::default();
    assert_eq!(
        unset.byte_sizes().expect("sizes").maintenance_bytes_per_sec,
        None
    );
    let sc = unset.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.maintenance_bytes_per_sec, 0);
    assert_eq!(sc.maintenance_backoff_ms, 0);
}

/// A file still setting the withdrawn client grant is refused at load,
/// naming the key, rather than starting with a setting that does nothing.
#[test]
fn a_withdrawn_client_grant_key_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(&path, "client_grant_mb: 16\n").unwrap();
    let refused = ServerConfig::load(Some(path.to_str().unwrap()))
        .expect_err("an unknown key is refused")
        .to_string();
    assert!(refused.contains("client_grant_mb"), "{refused}");
}

/// The compaction strategy, write slowdown rate, vector locality depth and
/// columnar encoding level parse from the file and reach the engine; left
/// unset, each keeps the engine's default.
#[test]
fn the_compaction_and_write_pacing_keys_reach_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "compaction_strategy: planned\nwrite_slowdown_mb_per_sec: 32\n\
         vector_locality_depth: 4\ncolumnar_encoded_from_level: 1\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    assert_eq!(
        c.byte_sizes().expect("sizes").write_slowdown_bytes_per_sec,
        Some(32 * 1024 * 1024)
    );
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(
        sc.compaction_strategy,
        coordinode_storage::engine::CompactionStrategyKind::Planned
    );
    assert_eq!(sc.vector_locality_depth, 4);
    assert_eq!(sc.columnar_encoded_from_level, 1);

    let unset = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid topology");
    assert_eq!(
        unset.compaction_strategy,
        coordinode_storage::engine::CompactionStrategyKind::Leveled
    );
    assert_eq!(unset.write_slowdown_bytes_per_sec, 0);
    assert_eq!(unset.vector_locality_depth, 0);
    assert_eq!(unset.columnar_encoded_from_level, 3);
}

/// The scan read-ahead and the blob file frame sizes parse from the file and
/// reach the engine, a zero included where zero turns the mechanism off; a
/// zero chunk size is refused when the file is read. Left unset, each keeps
/// the engine's default.
#[test]
fn the_read_ahead_and_blob_frame_keys_reach_the_storage_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "scan_read_ahead_bytes: 0\nblob_block_bytes: 32768\n\
         blob_chunk_bytes: 1048576\nblob_file_dictionary_bytes: 0\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.scan_read_ahead_bytes, 0);
    assert_eq!(sc.blob_block_bytes, 32 * 1024);
    assert_eq!(sc.blob_chunk_bytes.get(), 1 << 20);
    assert_eq!(sc.blob_file_dictionary_bytes, 0);

    std::fs::write(&path, "blob_chunk_bytes: 0\n").unwrap();
    assert!(
        ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
        "a value has no chunks of zero bytes"
    );

    let unset = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid topology");
    assert_eq!(unset.scan_read_ahead_bytes, 256 * 1024);
    assert_eq!(unset.blob_block_bytes, 8 * 1024);
    assert_eq!(unset.blob_chunk_bytes.get(), 256 * 1024);
    assert_eq!(unset.blob_file_dictionary_bytes, 64 * 1024);
}

#[test]
fn backpressure_thresholds_parse_and_reach_the_storage_config() {
    // Partial override: only the set keys change, the rest keep defaults,
    // and the resolved StorageConfig carries the merged limits.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "storage:\n  backpressure:\n    l0_stop: 12\n    bytes_stop: 1024\n    \
         memtable_stop: 4096\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.backpressure.l0_stop, 12);
    assert_eq!(sc.backpressure.bytes_stop, 1024);
    assert_eq!(sc.backpressure.memtable_stop, 4096);
    // Unset keys stay at their defaults.
    let defaults = coordinode_storage::engine::config::BackpressureLimits::default();
    assert_eq!(sc.backpressure.l0_slowdown, defaults.l0_slowdown);
    assert_eq!(sc.backpressure.bytes_slowdown, defaults.bytes_slowdown);
    assert_eq!(
        sc.backpressure.memtable_slowdown,
        defaults.memtable_slowdown
    );

    // An unknown key inside the section is a config error, not a silent no-op.
    std::fs::write(&path, "storage:\n  backpressure:\n    l0_sotp: 12\n").unwrap();
    assert!(
        ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
        "a typoed backpressure key must be rejected"
    );
}

/// The oplog section reaches the storage config; unset keys keep the engine
/// defaults, which are the full flush and the 64 MiB / 50000 rotation.
#[test]
fn oplog_settings_parse_and_reach_the_storage_config() {
    use coordinode_storage::engine::config::SyncMethod;

    let defaults = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid");
    assert_eq!(defaults.oplog_sync_method, SyncMethod::Full);
    assert_eq!(defaults.oplog_segment_max_bytes, 64 * 1024 * 1024);
    assert_eq!(defaults.oplog_segment_max_entries, 50_000);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "storage:\n  oplog:\n    sync_method: open_datasync\n    segment_max_entries: 1000\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.oplog_sync_method, SyncMethod::OpenDatasync);
    assert_eq!(sc.oplog_segment_max_entries, 1000);
    assert_eq!(sc.oplog_segment_max_bytes, defaults.oplog_segment_max_bytes);
    assert_eq!(sc.oplog_retention_secs, defaults.oplog_retention_secs);

    for method in ["full", "fsync"] {
        std::fs::write(
            &path,
            format!("storage:\n  oplog:\n    sync_method: {method}\n"),
        )
        .unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_ok(),
            "{method}"
        );
    }
}

/// The compression section reaches the storage config: the hot and cold
/// codecs with their zstd levels, the threshold and per-partition overrides;
/// unset keys keep the engine defaults.
#[test]
fn compression_settings_parse_and_reach_the_storage_config() {
    use coordinode_storage::engine::config::{CompressionCodec, CompressionConfig};
    use coordinode_storage::engine::partition::Partition;

    let defaults = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid");
    assert_eq!(defaults.compression, CompressionConfig::default());
    assert!(defaults.partition_compression.is_none());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "storage:\n  compression:\n    hot: { codec: zstd, level: 22 }\n    \
         cold: { codec: zstd, level: 22 }\n    cold_level_threshold: 2\n    \
         partitions:\n      idx: { codec: lz4 }\n      blob: { codec: none }\n",
    )
    .unwrap();
    let c = ServerConfig::load(Some(path.to_str().unwrap())).unwrap();
    let sc = c.resolve_storage_config().expect("valid topology");
    assert_eq!(sc.compression.hot_codec, CompressionCodec::Zstd(22));
    assert_eq!(sc.compression.cold_codec, CompressionCodec::Zstd(22));
    assert_eq!(sc.compression.cold_level_threshold, 2);
    let mut overrides = sc.partition_compression.expect("overrides");
    overrides.sort_by_key(|(p, _)| p.name());
    assert_eq!(
        overrides,
        [
            (Partition::Blob, CompressionCodec::None),
            (Partition::Idx, CompressionCodec::Lz4),
        ]
    );

    // A partial section changes only what it names; zstd without a level
    // takes the library default.
    std::fs::write(
        &path,
        "storage:\n  compression:\n    cold: { codec: zstd }\n",
    )
    .unwrap();
    let sc = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .resolve_storage_config()
        .expect("valid");
    assert_eq!(sc.compression.cold_codec, CompressionCodec::Zstd(3));
    assert_eq!(sc.compression.hot_codec, defaults.compression.hot_codec);
    assert_eq!(
        sc.compression.cold_level_threshold,
        defaults.compression.cold_level_threshold
    );
}

/// A codec, level, threshold or partition the engine cannot honour, and an
/// unknown key, are refused when the file is read, not at engine open.
#[test]
fn bad_compression_settings_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    for body in [
        "storage:\n  compression:\n    hot: { codec: brotli }\n",
        "storage:\n  compression:\n    hot: { codec: zstd, level: 23 }\n",
        "storage:\n  compression:\n    hot: { codec: lz4, level: 1 }\n",
        "storage:\n  compression:\n    cold_level_threshold: 8\n",
        "storage:\n  compression:\n    partitions:\n      nodes: { codec: lz4 }\n",
        "storage:\n  compression:\n    hot: { codec: lz4, lvl: 1 }\n",
        "storage:\n  compression:\n    warm: { codec: lz4 }\n",
    ] {
        std::fs::write(&path, body).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "accepted: {body}"
        );
    }
}

/// The journal's flush interval for volatile writes reaches the storage
/// config: unset keeps the engine default (MongoDB's 100 ms), `0` is a valid
/// "sync at once", and the removed drain section is refused as unknown.
#[test]
fn the_volatile_flush_interval_reaches_the_storage_config() {
    let defaults = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid");
    assert_eq!(defaults.volatile_flush_interval_ms, 100);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    for (body, expected) in [
        (
            "storage:\n  oplog:\n    volatile_flush_interval_ms: 20\n",
            20,
        ),
        ("storage:\n  oplog:\n    volatile_flush_interval_ms: 0\n", 0),
    ] {
        std::fs::write(&path, body).unwrap();
        let sc = ServerConfig::load(Some(path.to_str().unwrap()))
            .unwrap()
            .resolve_storage_config()
            .expect("valid topology");
        assert_eq!(sc.volatile_flush_interval_ms, expected, "{body}");
    }

    // The flush size bounds the unsynced tail: the default is PostgreSQL's
    // 1 MiB, and an operator's value replaces it.
    assert_eq!(defaults.volatile_flush_bytes, 1024 * 1024);
    std::fs::write(
        &path,
        "storage:\n  oplog:\n    volatile_flush_bytes: 65536\n",
    )
    .unwrap();
    let sc = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .resolve_storage_config()
        .expect("valid topology");
    assert_eq!(sc.volatile_flush_bytes, 65536);

    for body in [
        "storage:\n  oplog:\n    volatile_flush_bytes: -1\n",
        "storage:\n  oplog:\n    volatile_flush_interval_ms: -1\n",
        "storage:\n  volatile:\n    drain_interval_ms: 20\n",
    ] {
        std::fs::write(&path, body).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "accepted: {body}"
        );
    }
}

/// How often the member-local journal compacts reaches the storage config:
/// unset keeps 4096, an operator's value replaces it, and zero is refused
/// when the file is read.
#[test]
fn the_local_journal_compaction_reaches_the_storage_config() {
    let defaults = ServerConfig::default()
        .resolve_storage_config()
        .expect("valid");
    assert_eq!(defaults.local_journal_compact_entries, 4096);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    std::fs::write(
        &path,
        "storage:\n  oplog:\n    local_journal_compact_entries: 512\n",
    )
    .unwrap();
    let sc = ServerConfig::load(Some(path.to_str().unwrap()))
        .unwrap()
        .resolve_storage_config()
        .expect("valid topology");
    assert_eq!(sc.local_journal_compact_entries, 512);

    std::fs::write(
        &path,
        "storage:\n  oplog:\n    local_journal_compact_entries: 0\n",
    )
    .unwrap();
    assert!(ServerConfig::load(Some(path.to_str().unwrap())).is_err());
}

/// A sync method the engine does not have, a zero-sized segment and an
/// unknown key are refused when the file is read, not met at the first write.
#[test]
fn bad_oplog_settings_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    for body in [
        "storage:\n  oplog:\n    sync_method: sometimes\n",
        "storage:\n  oplog:\n    segment_max_bytes: 0\n",
        "storage:\n  oplog:\n    segment_max_entries: 0\n",
        "storage:\n  oplog:\n    sync_mode: full\n",
    ] {
        std::fs::write(&path, body).unwrap();
        assert!(
            ServerConfig::load(Some(path.to_str().unwrap())).is_err(),
            "accepted: {body}"
        );
    }
}
