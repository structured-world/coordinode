//! What a repair of the payload tree keeps, takes and refuses to take.

use super::*;
use crate::blob::repair::repair_payloads;
use crate::engine::rebuild::{Rebuild, RebuildRefusal};

/// Time for one thread to reach another; past it the test fails.
const MET_WITHIN: std::time::Duration = std::time::Duration::from_secs(30);

fn key_of(store: &BlobStore, data: &[u8]) -> Vec<u8> {
    let content = scoped(data);
    payload_key(&content, eligible_generation(store, &content))
}

fn payload(store: &BlobStore, key: &[u8]) -> Option<Vec<u8>> {
    let read = store.engine().get(Partition::Blob, key).expect("get");
    read.map(|bytes| bytes.to_vec())
}

fn chunk(tag: u8) -> Vec<u8> {
    vec![tag; 4096]
}

/// The catalog does not name an upload's payload before it is published, but
/// its staging record does: the tree that replaces the old one keeps it.
#[test]
fn a_replaced_tree_keeps_the_uploads_not_published_yet() {
    let (store, _dir) = open_store();
    put(&store, 1, &chunk(1));
    let written = upload(&store, &chunk(2));

    let repaired = repair_payloads(store.engine(), None, None, true).expect("repair");
    let expected = Rebuild::Rebuilt {
        versions: 2,
        replayed: 0,
    };
    assert_eq!(repaired, expected, "the published and the written payload");

    publish(&store, 2, &written).expect("publish the written upload");
    for tag in 1..=2 {
        assert_eq!(read_all(&store, &owner(tag)), chunk(tag), "blob {tag}");
    }
}

/// An upload between its record and its payloads keeps a repair waiting: in
/// that interval a payload the record names and the tree lacks would look
/// lost, and its upload be fenced.
#[test]
fn a_repair_waits_for_an_upload_to_write_what_it_recorded() {
    let (store, _dir) = open_store();
    put(&store, 1, &chunk(1));
    let data = chunk(2);
    let (blob, chunks) = create_blob(SharingScope::STORE, &data);
    let staging_id = store.oracle.next().as_raw();
    let (staged, held) = store.stage(staging_id, &blob).expect("stage");
    assert!(held.is_some(), "the upload has a payload to write");

    let engine = store.engine();
    let (told, waits) = std::sync::mpsc::channel();
    engine.tell_on_tree_set_wait(told);
    let repaired = std::thread::scope(|scope| {
        let repair = scope.spawn(|| repair_payloads(engine, None, None, true));
        waits
            .recv_timeout(MET_WITHIN)
            .expect("the repair waits for the upload");
        store.write_payload(&staged, &chunks, held).expect("write");
        repair.join().expect("no panic").expect("repair")
    });
    assert!(
        matches!(repaired, Rebuild::Rebuilt { versions: 2, .. }),
        "{repaired:?}"
    );

    let upload = StagedUpload {
        staging_id,
        staged,
        blob,
    };
    publish(&store, 2, &upload).expect("the upload was not fenced");
    assert_eq!(read_all(&store, &owner(2)), data);
}

/// An upload made while a repair replaces the tree is not lost with the old
/// one. The repair installs its tree only once the upload has met it: has
/// written into the old tree, or waits for the repair to end. Bug prevented:
/// the payload went to the tree about to be replaced.
#[test]
fn an_upload_made_during_a_repair_is_kept() {
    let (store, _dir) = open_store();
    put(&store, 1, &chunk(1));
    let engine = store.engine();
    let (given, content_read) = std::sync::mpsc::channel();
    let (go_on, may_install) = std::sync::mpsc::channel::<()>();
    engine.set_content_given_hook(Some(Box::new(move || {
        given.send(()).expect("the test waits for it");
        may_install.recv_timeout(MET_WITHIN).expect("told to go on");
    })));
    std::thread::scope(|scope| {
        let repair = scope.spawn(|| repair_payloads(engine, None, None, true));
        content_read
            .recv_timeout(MET_WITHIN)
            .expect("the repair has read the tree");
        let upload = scope.spawn(|| put(&store, 2, &chunk(2)));
        let until = std::time::Instant::now() + MET_WITHIN;
        while !upload.is_finished() && engine.tree_set_holds_kept_waiting() == 0 {
            assert!(
                std::time::Instant::now() < until,
                "the upload never met the repair"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        go_on.send(()).expect("the repair waits");
        let repaired = repair.join().expect("no panic").expect("repair");
        assert!(
            matches!(repaired, Rebuild::Rebuilt { versions: 1, .. }),
            "{repaired:?}"
        );
        upload.join().expect("the upload is made");
    });
    engine.set_content_given_hook(None);
    for tag in 1..=2 {
        assert_eq!(read_all(&store, &owner(tag)), chunk(tag), "blob {tag}");
    }
}

/// The row of a written payload is gone from the tree, as after a loss the
/// open salvaged, and whichever way the tree is repaired the upload does not
/// publish over nothing. Bug prevented: the row was taken for one the upload
/// had still to write.
#[test]
fn an_upload_whose_payload_vanished_is_not_published() {
    for damaged in [false, true] {
        let (store, _dir) = open_store();
        put(&store, 1, &chunk(1));
        let lost = upload(&store, &chunk(2));
        let whole = upload(&store, &chunk(3));
        let item = &lost.staged.contents[0];
        let key = payload_key(&item.content, item.generation);
        let engine = store.engine();
        engine.delete(Partition::Blob, &key).expect("lose it");
        // Of the loss alone, as an open names it.
        let range = [(key.clone(), key)];
        let ranges = (!damaged).then_some(&range[..]);

        let repaired = repair_payloads(engine, None, ranges, damaged).expect("repair");
        assert!(
            matches!(repaired, Rebuild::Rebuilt { .. }),
            "damaged: {damaged}: {repaired:?}"
        );
        let refused = publish(&store, 2, &lost).expect_err("its bytes are nowhere");
        assert!(
            matches!(refused, BlobError::Fenced),
            "damaged: {damaged}: {refused}"
        );
        publish(&store, 3, &whole).expect("the other upload is whole");
        assert_eq!(read_all(&store, &owner(3)), chunk(3));
    }
}

/// A repair of known ranges answers for the uploads in them alone: one whose
/// payload is out of them is not looked at, and stays as it was.
#[test]
fn a_range_repair_leaves_the_uploads_outside_it() {
    let (store, _dir) = open_store();
    let uploads: Vec<StagedUpload> = (1..=2).map(|tag| upload(&store, &chunk(tag))).collect();
    let engine = store.engine();
    let keys: Vec<Vec<u8>> = uploads
        .iter()
        .map(|upload| {
            let item = &upload.staged.contents[0];
            payload_key(&item.content, item.generation)
        })
        .collect();
    for key in &keys {
        engine
            .put(Partition::Blob, key, &chunk(9))
            .expect("other bytes under its key");
    }
    let range = [(keys[0].clone(), keys[0].clone())];
    let repaired = repair_payloads(engine, None, Some(&range), false).expect("repair");
    assert!(matches!(repaired, Rebuild::Rebuilt { .. }), "{repaired:?}");

    let staged = |upload: &StagedUpload| {
        engine
            .get(Partition::BlobRef, &staging_key(upload.staging_id))
            .expect("get")
            .is_some()
    };
    assert!(!staged(&uploads[0]), "the upload in the range is fenced");
    assert!(staged(&uploads[1]), "the other is out of the range");
}

/// An upload whose written payload is lost before it is published. The repair
/// cannot tell its caller, so the upload must be the one to refuse. Bug
/// prevented: the repair left the payload out and the publication, which
/// trusts what the upload wrote, succeeded over nothing.
#[test]
fn an_upload_whose_payload_is_lost_is_not_published() {
    let (store, _dir) = open_store();
    put(&store, 1, &chunk(1));
    let lost = upload(&store, &chunk(2));
    let whole = upload(&store, &chunk(3));
    let item = &lost.staged.contents[0];
    let key = payload_key(&item.content, item.generation);
    let engine = store.engine();
    engine
        .put(Partition::Blob, &key, &chunk(9))
        .expect("other bytes under its key");

    let repaired = repair_payloads(engine, None, None, true).expect("repair");
    assert!(matches!(repaired, Rebuild::Rebuilt { versions: 2, .. }));

    let refused = publish(&store, 2, &lost).expect_err("its bytes are nowhere");
    assert!(matches!(refused, BlobError::Fenced), "{refused}");
    assert!(store.open(&owner(2)).expect("open").is_none(), "no object");
    let content = scoped(&chunk(2));
    let named = engine
        .get(Partition::BlobRef, &catalog_key(&content))
        .expect("get");
    assert!(named.is_none(), "the catalog names no lost payload");

    publish(&store, 3, &whole).expect("the other upload is whole");
    put(&store, 2, &chunk(2));
    for tag in 1..=3 {
        assert_eq!(read_all(&store, &owner(tag)), chunk(tag), "blob {tag}");
    }
}

/// As above with a whole copy in the checkpoint: the upload is made good and
/// publishes.
#[test]
fn an_upload_whose_payload_a_checkpoint_has_is_published() {
    let (store, dir) = open_store();
    let staged = upload(&store, &chunk(2));
    let item = &staged.staged.contents[0];
    let key = payload_key(&item.content, item.generation);
    let engine = store.engine();
    let checkpoint = dir.path().join("checkpoint");
    engine.create_checkpoint(&checkpoint).expect("checkpoint");
    engine
        .put(Partition::Blob, &key, &chunk(9))
        .expect("other bytes under its key");

    let repaired = repair_payloads(engine, Some(&checkpoint), None, true).expect("repair");
    assert!(matches!(repaired, Rebuild::Rebuilt { versions: 1, .. }));
    publish(&store, 2, &staged).expect("publish");
    assert_eq!(read_all(&store, &owner(2)), chunk(2));
}

/// An upload that shares every content writes no payload, so it waits for no
/// repair.
#[test]
fn an_upload_that_writes_nothing_holds_no_trees() {
    let (store, _dir) = open_store();
    put(&store, 1, &chunk(1));
    let before = store.engine().tree_set_holds_granted();
    let shared = upload(&store, &chunk(1));
    assert_eq!(store.engine().tree_set_holds_granted(), before);
    publish(&store, 2, &shared).expect("publish");
    assert_eq!(read_all(&store, &owner(2)), chunk(1));
}

/// Neither way of repairing gives up what is left for a payload that is lost:
/// the tree reads as it did, and no rebuild is recorded as begun.
#[test]
fn a_payload_whole_nowhere_refuses_the_repair_and_leaves_the_rest() {
    let (store, _dir) = open_store();
    for tag in 1..=3 {
        put(&store, tag, &chunk(tag));
    }
    let keys: Vec<Vec<u8>> = (1..=3).map(|tag| key_of(&store, &chunk(tag))).collect();
    let engine = store.engine();
    engine.delete(Partition::Blob, &keys[1]).expect("lose one");

    for damaged in [false, true] {
        let refused = repair_payloads(engine, None, None, damaged).expect("no failure");
        assert_eq!(
            refused,
            Rebuild::Refused(RebuildRefusal::ContentLost),
            "damaged: {damaged}"
        );
        assert_eq!(payload(&store, &keys[0]), Some(chunk(1)));
        assert_eq!(payload(&store, &keys[1]), None);
        assert_eq!(payload(&store, &keys[2]), Some(chunk(3)));
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
    }
}

/// A full repair refused for a published payload that is lost answers for the
/// uploads all the same, wherever in the order of keys the loss stops it: one
/// whose payload is lost too does not publish on the instance that goes on,
/// one that is whole does. Bug prevented: the walk ended at the published
/// payload, and the upload after it published over nothing.
#[test]
fn a_refused_repair_still_fences_the_uploads_that_lost_their_payload() {
    let place = |tag: u8| payload_key(&scoped(&chunk(tag)), 0);
    let published = 1;
    let below = (2..=u8::MAX).find(|tag| place(*tag) < place(published));
    let above = (2..=u8::MAX).find(|tag| place(*tag) > place(published));
    for tag in [below, above] {
        let tag = tag.expect("a content on each side");
        let kept = if tag == 2 { 3 } else { 2 };
        let (store, _dir) = open_store();
        put(&store, published, &chunk(published));
        let lost = upload(&store, &chunk(tag));
        let whole = upload(&store, &chunk(kept));
        let item = &lost.staged.contents[0];
        let engine = store.engine();
        let named = key_of(&store, &chunk(published));
        for key in [&named, &payload_key(&item.content, item.generation)] {
            engine.delete(Partition::Blob, key).expect("lose it");
        }

        let refused = repair_payloads(engine, None, None, true).expect("no failure");
        assert_eq!(refused, Rebuild::Refused(RebuildRefusal::ContentLost));
        let refused = publish(&store, tag, &lost).expect_err("its bytes are nowhere");
        assert!(
            matches!(refused, BlobError::Fenced),
            "blob {tag}: {refused}"
        );
        publish(&store, kept, &whole).expect("the other upload is whole");
        assert_eq!(read_all(&store, &owner(kept)), chunk(kept));
        assert_eq!(payload(&store, &named), None, "the old tree stays");
    }
}

/// A checkpoint's copy is taken for what its bytes are: other bytes under the
/// payload's key do not stand in for it, the right ones do.
#[test]
fn a_checkpoint_copy_is_taken_only_with_the_bytes_its_key_names() {
    let (store, dir) = open_store();
    put(&store, 1, &chunk(1));
    let key = key_of(&store, &chunk(1));
    let engine = store.engine();
    let whole = dir.path().join("whole");
    engine.create_checkpoint(&whole).expect("checkpoint");
    engine
        .put(Partition::Blob, &key, &chunk(9))
        .expect("other bytes");
    let other = dir.path().join("other");
    engine.create_checkpoint(&other).expect("checkpoint");
    engine.delete(Partition::Blob, &key).expect("lose it");

    let refused = repair_payloads(engine, Some(&other), None, false).expect("no failure");
    assert_eq!(refused, Rebuild::Refused(RebuildRefusal::ContentLost));
    assert_eq!(payload(&store, &key), None, "the other bytes are not taken");

    let repaired = repair_payloads(engine, Some(&whole), None, false).expect("repair");
    assert!(matches!(repaired, Rebuild::Rebuilt { versions: 1, .. }));
    assert_eq!(read_all(&store, &owner(1)), chunk(1));
}
