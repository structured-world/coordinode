use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;
use crate::engine::footprint::Admit;

const LIMIT: u64 = 64 << 20;
const MIB: u64 = 1 << 20;

fn engine(limit: u64) -> (tempfile::TempDir, StorageEngine) {
    let dir = tempfile::tempdir().unwrap();
    let endpoint = EndpointConfig::new(
        "default",
        dir.path(),
        Media::Ssd,
        Durability::Durable,
        Tier::Warm,
    )
    .with_hard_limit_bytes(limit);
    let engine = StorageEngine::open(&StorageConfig::with_endpoints(vec![endpoint])).unwrap();
    (dir, engine)
}

/// A replacement needs what it holds at its worst moment: each new tree is
/// written before the one it replaces goes, and what went makes room for
/// the next.
#[test]
fn growth_peaks_while_the_old_tree_still_stands() {
    let peak = |steps: &[(u64, u64)]| {
        let mut growth = Growth::default();
        for &(new, held) in steps {
            growth.replace(new, held);
        }
        growth.peak
    };
    assert_eq!(peak(&[]), 0);
    assert_eq!(peak(&[(5, 5)]), 5, "both copies stand at once");
    assert_eq!(peak(&[(5, 5), (3, 0)]), 5, "the first one's room is reused");
    assert_eq!(peak(&[(5, 0), (3, 0)]), 8, "nothing was there to go");
    assert_eq!(peak(&[(1, 10), (4, 0)]), 1, "the store shrinks");
}

/// What an attempt lacked is over exactly when the endpoint may grow by that
/// much, and a lack of the disk when nothing says the disk is full.
#[test]
fn a_lack_is_over_once_exactly_that_room_is_there() {
    let (_dir, engine) = engine(LIMIT);
    engine.space().refresh();
    let footprint = engine.footprints().get("default").unwrap();
    let room = footprint.growth_room();
    let lack = |need| Lack::Endpoint {
        footprint: Arc::clone(footprint),
        need,
        beside: None,
    };
    assert!(lack(room).is_over(engine.space()));
    assert!(!lack(room + 1).is_over(engine.space()));
    assert!(Lack::Disk.is_over(engine.space()));
}

/// Work refused beside admitted writes lacks room on that endpoint until they
/// give back what it asked for, whatever files alone would leave it. What the
/// work itself held when it was refused is no room that came back, and what it
/// was admitted for since, cleaning up, is nothing it lacked. Bugs prevented:
/// the same work tried again at once, refused each time; and a wait for more
/// room than it needs.
#[test]
fn a_lack_beside_admitted_writes_lasts_until_they_give_enough_back() {
    let (_dir, engine) = engine(LIMIT);
    engine.space().refresh();
    let footprint = engine.footprints().get("default").unwrap();
    let quarter = footprint.growth_room() / 4;
    let others = footprint.admit(2 * quarter, Admit::Recovery).unwrap();

    let probe = engine.footprints().probe_lack();
    let own = footprint.admit(quarter, Admit::Recovery).unwrap();
    footprint
        .admit(2 * quarter, Admit::Recovery)
        .expect_err("a quarter is left");
    let cleaning = footprint.admit(quarter, Admit::Recovery).unwrap();
    drop(own);
    drop(cleaning);
    let lack = probe.found();
    assert!(
        matches!(&lack, Lack::Endpoint { footprint: full, .. } if Arc::ptr_eq(full, footprint)),
        "{lack:?}"
    );
    assert!(
        !lack.is_over(engine.space()),
        "it needs three quarters, two are free"
    );
    drop(others);
    let fourth = footprint.admit(quarter, Admit::Recovery).unwrap();
    assert!(lack.is_over(engine.space()), "three quarters are enough");
    drop(fourth);
}

/// A refused client write needs room below the ceiling client writes are held
/// to, not the reserve above it.
#[test]
fn a_lack_of_client_room_is_not_over_while_only_the_reserve_is_free() {
    let (_dir, engine) = engine(LIMIT);
    engine.space().refresh();
    let footprint = engine.footprints().get("default").unwrap();
    let taken = footprint.client_ceiling() - footprint.committed();
    let others = footprint.admit(taken, Admit::Recovery).unwrap();

    let probe = engine.footprints().probe_lack();
    footprint
        .admit(1, Admit::Client)
        .expect_err("the rest is the reserve");
    let lack = probe.found();
    assert!(matches!(lack, Lack::Endpoint { .. }), "{lack:?}");
    assert!(footprint.growth_room() > 1);
    assert!(!lack.is_over(engine.space()));
    drop(others);
    assert!(lack.is_over(engine.space()));
}

/// While an install is under way every new view stands below it: it holds
/// what was there before and nothing written since, though the store's clock
/// has moved on. An attempt taken again changes nothing, and the end of the
/// install lets views past it.
#[test]
fn views_bound_during_an_install_stand_below_it() {
    let (_dir, engine) = engine(LIMIT);
    engine.put(Partition::Node, b"node:1:a", b"old").unwrap();
    let deployment = engine.deployment();
    let read = |at: lsm_tree::SeqNo, key: &[u8]| {
        engine
            .snapshot_get(&at, Partition::Node, key)
            .unwrap()
            .map(|value| value.to_vec())
    };

    deployment.begin_install();
    assert!(deployment.install_unfinished());
    let held = engine.snapshot();
    engine.put(Partition::Node, b"node:1:b", b"new").unwrap();
    deployment.begin_install();
    assert_eq!(engine.snapshot(), held, "the first attempt's hold stands");
    assert_eq!(read(held, b"node:1:a").as_deref(), Some(b"old".as_slice()));
    assert_eq!(read(held, b"node:1:b"), None);

    deployment.finish_install();
    assert!(!deployment.install_unfinished());
    let after = engine.snapshot();
    assert_eq!(read(after, b"node:1:b").as_deref(), Some(b"new".as_slice()));
    // Nothing is held twice or released twice.
    deployment.finish_install();
    assert_eq!(engine.pending_commits().in_flight(), 0);
}

/// Views stay held while either reason stands: trees being replaced, or a
/// whole snapshot not published yet, whichever ends first.
#[test]
fn views_are_held_until_every_install_is_over() {
    let (_dir, engine) = engine(LIMIT);
    let deployment = engine.deployment();
    let in_flight = || engine.pending_commits().in_flight();

    // The second install is over before the first is published.
    deployment.begin_install();
    deployment.finish_install_unpublished();
    let held = engine.snapshot();
    engine.put(Partition::Node, b"node:1:a", b"v").unwrap();
    deployment.begin_install();
    deployment.finish_install();
    assert!(deployment.install_unfinished());
    assert_eq!(engine.snapshot(), held);
    deployment.publish_install();
    assert!(!deployment.install_unfinished());
    assert_eq!(in_flight(), 0);

    // The first is published while the second still replaces trees.
    deployment.begin_install();
    deployment.finish_install_unpublished();
    let held = engine.snapshot();
    deployment.begin_install();
    engine.put(Partition::Node, b"node:1:b", b"v").unwrap();
    deployment.publish_install();
    assert!(deployment.install_unfinished());
    assert_eq!(engine.snapshot(), held);
    deployment.finish_install();
    assert!(!deployment.install_unfinished());
    assert!(engine.snapshot() > held);
    assert_eq!(in_flight(), 0);

    // Nothing to publish holds nothing.
    deployment.publish_install();
    assert!(!deployment.install_unfinished());
}

/// The room is measured against the endpoint's limit as it is now, and the
/// shortage names the endpoint with what it needs and has.
#[test]
fn a_replacement_fits_only_the_room_the_limit_leaves() {
    let (_dir, engine) = engine(LIMIT);
    let deployment = engine.deployment();
    let node = engine.tree_id(Partition::Node);
    let room = |bytes| deployment.room_to_replace([(node, bytes)], 0).unwrap();
    assert!(room(8 * MIB).fits(engine.space()));
    let short = room(LIMIT);
    assert!(!short.fits(engine.space()));
    let (endpoint, need, free) = short.tightest().unwrap();
    assert_eq!((endpoint, need), ("default", LIMIT));
    assert!(free < LIMIT);
    let footprint = engine.footprints().get("default").unwrap();
    footprint.set_limit(2 * LIMIT, 0);
    assert!(short.fits(engine.space()), "the limit was raised");

    // The records written beside a tiny tree count.
    assert_eq!(room(1).tightest().unwrap().1, LEAST);
}

/// A namespace this store does not hold yet replaces nothing, and tables are
/// written beside everything: both count in full.
#[test]
fn trees_and_tables_the_store_lacks_count_in_full() {
    let (_dir, engine) = engine(LIMIT);
    let absent = TreeId {
        scope: crate::engine::scope::Scope::Namespace(crate::engine::scope::NamespaceId::from_raw(
            4242,
        )),
        part: Partition::Node,
    };
    let room = engine
        .deployment()
        .room_to_replace([(absent, 5 * MIB)], 3 * MIB)
        .unwrap();
    assert_eq!(room.tightest().unwrap().1, 8 * MIB);
}

/// Without a hard limit only the disk is asked.
#[test]
fn a_store_without_a_limit_asks_the_disk_alone() {
    let (_dir, engine) = engine(0);
    let node = engine.tree_id(Partition::Node);
    let room = engine
        .deployment()
        .room_to_replace([(node, LIMIT)], 0)
        .unwrap();
    assert!(room.tightest().is_none());
    engine.space().refresh();
    assert!(room.fits(engine.space()));
    let endless = engine
        .deployment()
        .room_to_replace([(node, u64::MAX / 4)], 0)
        .unwrap();
    assert!(!endless.fits(engine.space()));
}
