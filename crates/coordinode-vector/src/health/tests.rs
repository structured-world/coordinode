use super::*;

#[test]
fn ready_round_trip() {
    let h = HealthSignal::new_ready();
    assert_eq!(h.snapshot(), IndexHealthState::Ready { indexed_hlc: 0 });
    assert!(h.snapshot().is_ready());
    assert_eq!(h.snapshot().label(), "ready");
}

#[test]
fn rebuilding_publishes_progress_and_eta() {
    let h = HealthSignal::new_rebuilding();
    h.report_rebuild_progress(0.42, 12_345);
    match h.snapshot() {
        IndexHealthState::Rebuilding {
            progress, eta_ms, ..
        } => {
            // Fixed-point round-trip: 0.42 * 10_000 = 4200 → 0.42.
            assert!((progress - 0.42).abs() < 1e-3, "got {progress}");
            assert_eq!(eta_ms, 12_345);
        }
        other => panic!("expected Rebuilding, got {other:?}"),
    }
}

/// A handed-over index reads as rebuilding at full progress, the build no
/// longer owns its writes, and it turns ready only from that state.
#[test]
fn a_handed_over_index_is_rebuilding_until_marked_ready() {
    let h = HealthSignal::new_rebuilding();
    assert!(h.build_owns_writes());
    assert!(
        !h.mark_ready_after_handover(),
        "a build still scanning is not marked ready"
    );
    assert!(h.snapshot().is_rebuilding());

    h.hand_over();
    assert!(!h.build_owns_writes(), "the writers maintain it now");
    match h.snapshot() {
        IndexHealthState::Rebuilding { progress, .. } => assert_eq!(progress, 1.0),
        other => panic!("expected rebuilding, got {other:?}"),
    }

    assert!(h.mark_ready_after_handover());
    assert!(h.snapshot().is_ready());
    assert!(!h.build_owns_writes());
    assert!(
        !h.mark_ready_after_handover(),
        "only a handed-over index turns ready"
    );
}

/// A newer build that starts after an older one handed over takes the
/// writes back, and the older build's mark leaves it rebuilding.
#[test]
fn a_newer_build_is_not_overruled_by_an_older_mark() {
    let h = HealthSignal::new_rebuilding();
    h.hand_over();
    h.report_rebuild_progress(0.0, 0);
    assert!(h.build_owns_writes());
    assert!(!h.mark_ready_after_handover());
    assert!(h.snapshot().is_rebuilding());
}

#[test]
fn report_progress_clamps_out_of_range() {
    let h = HealthSignal::new_rebuilding();

    h.report_rebuild_progress(1.5, 0);
    match h.snapshot() {
        IndexHealthState::Rebuilding { progress, .. } => assert_eq!(progress, 1.0),
        other => panic!("expected Rebuilding, got {other:?}"),
    }

    h.report_rebuild_progress(-0.3, 0);
    match h.snapshot() {
        IndexHealthState::Rebuilding { progress, .. } => assert_eq!(progress, 0.0),
        other => panic!("expected Rebuilding, got {other:?}"),
    }
}

#[test]
fn rebuilding_then_ready_clears_progress() {
    let h = HealthSignal::new_rebuilding();
    h.report_rebuild_progress(0.7, 5_000);
    h.mark_ready();
    assert!(h.snapshot().is_ready());
}

#[test]
fn offline_carries_reason() {
    let h = HealthSignal::new_ready();
    h.mark_offline("segment_lost");
    match h.snapshot() {
        IndexHealthState::Offline { reason } => assert_eq!(reason, "segment_lost"),
        other => panic!("expected Offline, got {other:?}"),
    }
    assert!(h.snapshot().is_offline());
}

#[test]
fn offline_back_to_ready_clears_reason() {
    let h = HealthSignal::new_ready();
    h.mark_offline("disk_io");
    h.mark_ready();
    assert!(h.snapshot().is_ready());
    // Now go to Offline again and confirm the old reason did not leak.
    h.mark_offline("manual_disable");
    match h.snapshot() {
        IndexHealthState::Offline { reason } => assert_eq!(reason, "manual_disable"),
        other => panic!("expected Offline, got {other:?}"),
    }
}

#[test]
fn indexed_hlc_advances_monotonically() {
    let h = HealthSignal::new_ready();
    assert_eq!(h.indexed_hlc(), 0);
    h.advance_indexed_hlc(100);
    assert_eq!(h.indexed_hlc(), 100);
    // Out-of-order / replayed apply must not move the watermark back.
    h.advance_indexed_hlc(50);
    assert_eq!(h.indexed_hlc(), 100);
    h.advance_indexed_hlc(150);
    assert_eq!(h.indexed_hlc(), 150);
    // Surfaced through the snapshot's Ready variant.
    assert_eq!(h.snapshot(), IndexHealthState::Ready { indexed_hlc: 150 });
}

/// A cut claimed while a build owns the index, or has handed it over, is not
/// its freshness yet and is there for the build to publish; a claim that
/// finds the index ready is told so, for the build may be gone.
#[test]
fn a_claim_on_an_unfinished_index_is_left_for_its_build() {
    let h = HealthSignal::new_rebuilding();
    h.advance_indexed_hlc(10);
    assert!(h.claim_once_built(20));
    h.hand_over();
    assert!(h.claim_once_built(30));
    assert!(h.claim_once_built(25), "an older cut changes nothing");
    assert_eq!(h.snapshot().indexed_hlc(), Some(10));
    assert_eq!(h.claimed_unbuilt(), 30);
    assert_eq!(h.claim_left(), None, "its build is still to publish it");

    assert!(h.mark_ready_after_handover());
    assert_eq!(h.claim_left(), Some(30), "and has not yet");
    assert!(!h.claim_once_built(40), "no build is left to publish it");
    assert_eq!(h.indexed_hlc(), 10, "and it is no freshness by itself");

    h.mark_offline("disk_io");
    assert!(h.claim_once_built(50), "the rebuild publishes it");
}

#[test]
fn indexed_hlc_survives_state_transitions() {
    let h = HealthSignal::new_ready();
    h.advance_indexed_hlc(500);
    // A rebuild still reports the watermark it has folded so far.
    h.report_rebuild_progress(0.3, 1_000);
    assert_eq!(h.snapshot().indexed_hlc(), Some(500));
    h.advance_indexed_hlc(700);
    // mark_ready leaves the watermark intact (orthogonal axes).
    h.mark_ready();
    assert_eq!(h.snapshot(), IndexHealthState::Ready { indexed_hlc: 700 });
    // Offline has no watermark.
    h.mark_offline("seg");
    assert_eq!(h.snapshot().indexed_hlc(), None);
}

#[test]
fn concurrent_readers_observe_consistent_state() {
    // Build path mutates state from one writer; search path readers
    // observe consistent snapshots (never see a discriminant from one
    // state with a progress from another).
    use std::sync::atomic::AtomicBool;
    use std::thread;

    let h = HealthSignal::new_rebuilding();
    let stop = Arc::new(AtomicBool::new(false));

    let mut readers = Vec::new();
    for _ in 0..4 {
        let h = h.clone();
        let stop = stop.clone();
        readers.push(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                // Every snapshot must encode a self-consistent state:
                // if it's Rebuilding, the progress must be in range.
                if let IndexHealthState::Rebuilding { progress, .. } = h.snapshot() {
                    assert!((0.0..=1.0).contains(&progress));
                }
            }
        }));
    }

    for i in 0..1_000u32 {
        let p = (i as f32 / 1_000.0).min(1.0);
        h.report_rebuild_progress(p, 1_000 - i as u64);
        h.advance_indexed_hlc(i as u64);
    }
    h.mark_ready();
    stop.store(true, Ordering::Relaxed);
    for r in readers {
        r.join().unwrap();
    }
}

#[test]
fn encode_decode_round_trip() {
    for kind in 0..=2u32 {
        for progress in [0, 1, 5_000, 9_999, 10_000] {
            let raw = encode(kind, progress);
            assert_eq!(decode(raw), (kind, progress));
        }
    }
}

/// Only a turn to ready or offline is told to those waiting for a build to
/// end; its progress, its handover and the watermark wake nobody, and neither
/// does a handover a newer build has undone.
#[test]
fn only_an_ended_build_is_told_to_its_waiters() {
    let h = HealthSignal::new_rebuilding();
    let start = h.turned().seen();
    h.report_rebuild_progress(0.5, 10);
    h.advance_indexed_hlc(7);
    assert!(!h.mark_ready_after_handover(), "not handed over");
    h.hand_over();
    assert_eq!(h.turned().seen(), start);

    assert!(h.mark_ready_after_handover());
    assert_eq!(h.turned().seen(), start + 1);
    h.report_rebuild_progress(0.0, 0);
    h.mark_offline("disk_io");
    assert_eq!(h.turned().seen(), start + 2);
    h.mark_ready();
    assert_eq!(h.turned().seen(), start + 3);
}
