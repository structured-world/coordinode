use std::sync::Arc;

use super::count_requested;
use crate::engine::copy_book::Counting;
use crate::engine::open_sets::{OpenSets, SetTrees};
use crate::engine::scope::{NamespaceId, Scope};

/// Sets of two namespaces holding no trees, whose counts finish at once.
fn sets() -> (OpenSets, Arc<SetTrees>, Arc<SetTrees>) {
    let set = |raw| Arc::new(SetTrees::new(Scope::Namespace(NamespaceId::from_raw(raw))));
    let (a, b) = (set(1), set(2));
    let sets = OpenSets::new(
        SetTrees::new(Scope::System),
        [Arc::clone(&a), Arc::clone(&b)],
    );
    (sets, a, b)
}

fn done(set: &SetTrees) -> bool {
    *set.copy_book().lock().counting() == Counting::Done
}

/// The demand protocol loses no request: a namespace asking after a count
/// was served wakes the maintenance again and is counted by itself; a
/// request while the demand is already up wakes nothing more; a count is
/// done only for the namespaces that asked; and with nobody asking a pass
/// does nothing.
#[test]
fn every_request_is_served_and_wakes_the_maintenance_once() {
    let (sets, a, b) = sets();
    assert!(!count_requested(&sets, 0), "nobody asked");
    assert!(!done(&a) && !done(&b), "no count without a request");

    a.request_copy_count();
    assert!(sets.request_copy_counts(), "the first request wakes");
    assert!(!sets.request_copy_counts(), "a second one does not");
    assert!(!count_requested(&sets, 0), "a's count is done");
    assert!(done(&a));
    assert!(!done(&b), "b never asked");

    // B asks once the pass that served a is over, then nothing else
    // happens: its request wakes the maintenance by itself.
    b.request_copy_count();
    assert!(sets.request_copy_counts(), "b's request wakes again");
    assert!(!count_requested(&sets, 0));
    assert!(done(&b), "b is counted with no other request");
    assert!(!count_requested(&sets, 0), "nothing left asked");
}
