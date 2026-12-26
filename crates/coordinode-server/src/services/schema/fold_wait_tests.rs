//! Catalog calls that wait, for the fold of an earlier change held back by a
//! commit in flight or for the proof of what they published: the database
//! serves everyone else meanwhile, and a call given up ends its wait. Given up
//! before its commit it changes nothing; after it, what it published stands.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
use coordinode_core::txn::command::ActingContext;
use coordinode_embed::{Database, DatabaseError, Intent, LabelDeclaration, SchemaPackage};
use parking_lot::RwLock;

use super::{ChangeBounds, ParsedPublication, SchemaServiceImpl, publish_here};
use crate::proto::v2::graph as schema;
use crate::proto::v2::graph::schema_service_server::SchemaService;
use crate::services::namespace::NamedRequest as Request;

/// How long a step that needs no fold may take before the test fails.
pub(super) const PATIENCE: Duration = Duration::from_secs(20);

/// A type `name` implying `implies`.
pub(super) fn label(name: &str, implies: &[&str]) -> schema::CreateLabelRequest {
    schema::CreateLabelRequest {
        name: name.to_string(),
        properties: vec![schema::PropertyDefinition {
            name: "title".to_string(),
            r#type: Some(schema::PropertyType {
                r#type: Some(schema::property_type::Type::Scalar(
                    schema::ScalarType::String as i32,
                )),
            }),
            required: false,
            default_value: None,
        }],
        computed_properties: vec![],
        schema_mode: schema::SchemaMode::Strict as i32,
        temporal: false,
        kind: schema::LabelKind::Type as i32,
        implies: implies.iter().map(|l| (*l).to_string()).collect(),
    }
}

/// The publication having the type `Chore`, at `revision`, imply `Thing`.
fn chore_implies_thing(revision: u64) -> schema::PublishSchemaRequest {
    let label = label("Chore", &["Thing"]);
    schema::PublishSchemaRequest {
        labels: vec![schema::LabelDeclaration {
            name: label.name,
            properties: label.properties,
            computed_properties: vec![],
            schema_mode: label.schema_mode,
            temporal: false,
            expected_revision: Some(revision),
            kind: label.kind,
            implies: label.implies,
        }],
        edge_types: vec![],
        constraints: vec![],
        operation: None,
        ready_wait: None,
    }
}

/// A service whose type `Task` came to imply `Thing` with the fold of that
/// change held back by a commit in flight.
pub(super) struct FoldHeld {
    pub(super) svc: Arc<SchemaServiceImpl>,
    /// The revision `Chore` stands at.
    pub(super) chore: u64,
    /// The commit that put `Chore` at that revision.
    chore_changed_at: Option<u64>,
    /// Told when the first call to wait for the fold has parked.
    pub(super) waits: Receiver<()>,
    end: Sender<()>,
    holder: std::thread::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl FoldHeld {
    pub(super) async fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let database = Database::open(dir.path()).expect("open database");
        let svc = Arc::new(SchemaServiceImpl::new(Arc::new(RwLock::new(database))));
        let mut chore = 0;
        for name in ["Thing", "Task", "Chore"] {
            chore = svc
                .create_label(Request::new(label(name, &[])))
                .await
                .expect("create")
                .into_inner()
                .schema_revision;
        }

        let engine = svc.database().read().engine_shared();
        let (hold, held) = channel();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            let (admitted, admission) = channel();
            let (end, ended) = channel::<()>();
            let holder = std::thread::spawn(move || {
                let oracle = engine.oracle().expect("oracle");
                let (_, held) = engine
                    .pending_commits()
                    .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                    .expect("hold a commit in flight");
                admitted.send(()).expect("the proof waits for it");
                // A test that failed ends it too.
                ended.recv().unwrap_or_default();
                drop(held);
            });
            admission.recv().expect("the commit is admitted");
            hold.send((end, holder)).expect("the test takes it");
        }));
        // Answered once its proof puts it in force: no view holds it while
        // the commit is in flight.
        let options = coordinode_embed::db::StatementOptions {
            read_concern: Some(coordinode_core::txn::read_concern::ReadConcern {
                readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
                ..Default::default()
            }),
            ..Default::default()
        };
        let altered = svc
            .database()
            .read()
            .execute_cypher_shared_with(
                "ALTER NODE TYPE Task SET IMPLIES (Thing)",
                None,
                None,
                &options,
            )
            .expect("alter");
        assert_eq!(
            altered.rows[0].get("operation"),
            Some(&coordinode_core::graph::types::Value::Null),
            "in force, not still being proved: {:?}",
            altered.rows
        );
        let (end, holder) = held.recv().expect("the commit in flight");

        Self {
            chore_changed_at: label_changed_at(&svc, "Chore"),
            svc,
            chore,
            waits: next_fold_wait(),
            end,
            holder,
            _dir: dir,
        }
    }

    /// Nothing of a change of `Chore` is in the catalog, by its record as it
    /// stands: a view would not show one made above the commit held.
    pub(super) fn assert_chore_untouched(&self) {
        assert!(self.chore_changed_at.is_some());
        assert_eq!(
            label_changed_at(&self.svc, "Chore"),
            self.chore_changed_at,
            "Chore was changed with the fold still held back"
        );
    }

    /// Everything a call waiting for the fold leaves to others: the database
    /// exclusively, and a change that shares nothing with it.
    pub(super) async fn assert_serves_others(&self) {
        assert!(
            self.svc.database().try_write_for(PATIENCE).is_some(),
            "the waiting call holds the database"
        );
        // Answered at its commit, with the commit held still in flight.
        let beside = self
            .svc
            .publish_schema(Request::new(schema::PublishSchemaRequest {
                edge_types: vec![schema::EdgeTypeDeclaration {
                    name: "FOLLOWS".to_string(),
                    ..Default::default()
                }],
                ..Default::default()
            }))
            .await
            .expect("a change that shares nothing")
            .into_inner();
        assert!(beside.committed, "{beside:?}");
        assert!(edge_type_changed_at(&self.svc, "FOLLOWS").is_some());
    }

    /// End the commit in flight; the fold goes through.
    pub(super) fn release(self) -> (Arc<SchemaServiceImpl>, tempfile::TempDir) {
        self.end.send(()).expect("the holder waits");
        self.holder.join().expect("the commit ends");
        (self.svc, self._dir)
    }
}

/// Told when the next call to wait for a fold has parked.
fn next_fold_wait() -> Receiver<()> {
    let (parked, waits) = channel();
    *coordinode_query::index::lifecycle::ON_FOLD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    waits
}

/// The commit that last changed the definition of label `name`, by its record
/// as it stands, whatever a view shows.
fn label_changed_at(svc: &SchemaServiceImpl, name: &str) -> Option<u64> {
    let engine = svc.database().read().engine_shared();
    coordinode_modality::LocalSchemaStore::new(&engine)
        .label_changed_at(name)
        .expect("the record")
}

/// Whether label `name` has a definition in the catalog as it stands,
/// whatever a view shows. Its name alone may be bound earlier, by a commit of
/// its own, which [`label_changed_at`] reports too.
fn label_defined(svc: &SchemaServiceImpl, name: &str) -> bool {
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::LabelBinding;
    let engine = svc.database().read().engine_shared();
    engine
        .get(
            coordinode_storage::engine::partition::Partition::Schema,
            &encode_label_current_revision_key(name),
        )
        .expect("the record")
        .is_some_and(|bytes| {
            let binding = LabelBinding::decode(&bytes).expect("a binding");
            binding.declared_revision() != 0
        })
}

/// [`label_changed_at`] of the edge type `name`.
fn edge_type_changed_at(svc: &SchemaServiceImpl, name: &str) -> Option<u64> {
    let engine = svc.database().read().engine_shared();
    coordinode_modality::LocalSchemaStore::new(&engine)
        .edge_type_changed_at(name)
        .expect("the record")
}

/// The label `Errand` implying `Thing` and the temporal edge type
/// `FOLLOWS`, published beside the commit `held` keeps in flight. Their
/// calls answer once a view holds them, so after it ends.
async fn define_beside(
    held: &FoldHeld,
) -> (
    tokio::task::JoinHandle<Result<tonic::Response<schema::Label>, tonic::Status>>,
    tokio::task::JoinHandle<Result<tonic::Response<schema::EdgeType>, tonic::Status>>,
) {
    let svc = Arc::clone(&held.svc);
    let errand = tokio::spawn(async move {
        svc.create_label(Request::new(label("Errand", &["Thing"])))
            .await
    });
    let svc = Arc::clone(&held.svc);
    let made = tokio::spawn(async move { svc.create_edge_type(Request::new(follows(true))).await });
    let published = async {
        while !label_defined(&held.svc, "Errand")
            || edge_type_changed_at(&held.svc, "FOLLOWS").is_none()
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(PATIENCE, published)
        .await
        .expect("both are published with the fold still held back");
    (errand, made)
}

/// A label some node carries is known by name and has no definition until one
/// is published.
/// Bug prevented: a test took the name of a type being defined for its
/// definition and ended the commit in flight before that was published.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_name_bound_is_not_a_definition() {
    let (svc, _dir) = service();
    svc.database()
        .read()
        .execute_cypher_shared("CREATE (:Errand)", None, None, None, None)
        .expect("a node");
    assert!(
        label_changed_at(&svc, "Errand").is_some(),
        "its name is bound"
    );
    assert!(!label_defined(&svc, "Errand"));

    svc.create_label(Request::new(label("Errand", &[])))
        .await
        .expect("define");
    assert!(label_defined(&svc, "Errand"));
}

/// The definition of `name` in the database of `svc`, when it has one.
pub(super) fn stored(svc: &SchemaServiceImpl, name: &str) -> Option<LabelSchema> {
    svc.database()
        .read()
        .label_schemas()
        .expect("schemas")
        .into_iter()
        .find(|s| s.name == name)
}

/// A service over a fresh database, with no label defined.
pub(super) fn service() -> (Arc<SchemaServiceImpl>, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Database::open(dir.path()).expect("open database");
    let svc = Arc::new(SchemaServiceImpl::new(Arc::new(RwLock::new(database))));
    (svc, dir)
}

/// Hold the next proof of a definition before it concludes anything: told
/// once it is reached, it goes on when the sender is used or dropped.
pub(super) fn hold_next_proof() -> (Receiver<()>, Sender<()>) {
    let (reach, reached) = channel();
    let (resume, go_on) = channel::<()>();
    *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
        reach.send(()).unwrap_or_default();
        go_on.recv().unwrap_or_default();
    }));
    (reached, resume)
}

/// A call served by a runtime of its own, so that the end of everything it
/// started, the blocking part included, can be waited for.
pub(super) struct ServedApart {
    runtime: tokio::runtime::Runtime,
    call: tokio::task::JoinHandle<()>,
}

impl ServedApart {
    pub(super) fn new(call: impl Future<Output = ()> + Send + 'static) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("a runtime");
        let call = runtime.spawn(call);
        Self { runtime, call }
    }

    /// Drop the call as its client leaving does, and wait until its blocking
    /// part has returned: closing a runtime waits for that.
    pub(super) async fn client_leaves(self) {
        self.call.abort();
        let gone = tokio::time::timeout(PATIENCE, self.call)
            .await
            .expect("the call holds its handler")
            .expect_err("the call was dropped");
        assert!(gone.is_cancelled(), "{gone:?}");
        let runtime = self.runtime;
        let (closed, ended) = channel();
        std::thread::spawn(move || {
            drop(runtime);
            closed.send(()).unwrap_or_default();
        });
        ended
            .recv_timeout(PATIENCE)
            .expect("the call went on waiting for a client that left");
    }
}

/// A publication waiting for a fold holds nothing others need, and is
/// published once the fold goes through.
/// Bug prevented: it kept the database locked through the wait, so one call
/// that needs it exclusively, and every call behind that one, waited too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publication_waiting_for_a_fold_serves_others() {
    let held = FoldHeld::new().await;
    let svc = Arc::clone(&held.svc);
    let change = chore_implies_thing(held.chore);
    let publishing = tokio::spawn(async move { svc.publish_schema(Request::new(change)).await });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    held.assert_serves_others().await;
    held.assert_chore_untouched();
    assert!(!publishing.is_finished(), "it still waits for the fold");

    let (_svc, _dir) = held.release();
    let published = publishing
        .await
        .expect("the call ends")
        .expect("publish")
        .into_inner();
    assert!(published.committed);
}

/// A publication whose client went away while it waited for a fold serves
/// others meanwhile, ends with the fold still held back and changes nothing.
/// Bug prevented: a change went on for a client that had left.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publication_whose_client_left_the_wait_publishes_nothing() {
    let held = FoldHeld::new().await;
    let revision = held.chore;
    let svc = Arc::clone(&held.svc);
    let publishing = ServedApart::new(async move {
        let answered = svc
            .publish_schema(Request::new(chore_implies_thing(revision)))
            .await;
        panic!("answered with the fold held: {answered:?}");
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");
    held.assert_serves_others().await;

    // The whole call has ended with the fold still held back.
    publishing.client_leaves().await;
    held.assert_chore_untouched();

    let (svc, _dir) = held.release();
    let chore = stored(&svc, "Chore").expect("Chore");
    assert!(chore.implies().is_empty() && chore.candidate().is_none());
    assert_eq!(chore.schema_revision, revision);
    let published = svc
        .publish_schema(Request::new(chore_implies_thing(revision)))
        .await
        .expect("still at the revision it was asked at")
        .into_inner();
    assert!(published.committed);
}

/// New definitions beside a held fold are published at once, a type implying
/// the label being folded too, since it has no stored nodes whose entries
/// could move. They are answered as they were made, once the commit in
/// flight has landed and a view holds them.
/// Bug prevented: the answer was looked up by name afterwards, so a success
/// came back as an internal error while any commit was in flight.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn definitions_beside_a_held_fold_are_answered_as_made() {
    let held = FoldHeld::new().await;
    let (errand, made) = define_beside(&held).await;
    assert!(
        held.waits.try_recv().is_err(),
        "neither waited for the fold"
    );

    let (svc, _dir) = held.release();
    let errand = errand
        .await
        .expect("the call ends")
        .expect("a type with no stored nodes")
        .into_inner();
    let made = made
        .await
        .expect("the call ends")
        .expect("an edge type")
        .into_inner();
    assert_eq!(errand.implies, ["Thing"]);
    assert!(made.temporal);
    let stands = stored(&svc, "Errand").expect("defined");
    assert_eq!(stands.schema_revision, errand.schema_revision);
    let types = svc
        .list_edge_types(Request::new(schema::ListEdgeTypesRequest {}))
        .await
        .expect("list")
        .into_inner()
        .edge_types;
    assert_eq!(types, [made]);
}

/// The edge type `FOLLOWS`, temporal or not.
fn follows(temporal: bool) -> schema::CreateEdgeTypeRequest {
    schema::CreateEdgeTypeRequest {
        name: "FOLLOWS".to_string(),
        properties: vec![],
        temporal,
        discriminator: String::new(),
    }
}

/// Refused for another definition of the name: made already, or met at the
/// commit, a conflict to run again.
fn assert_refused_by_type(refused: &tonic::Status) {
    assert!(
        matches!(
            refused.code(),
            tonic::Code::AlreadyExists | tonic::Code::Aborted
        ),
        "{refused:?}"
    );
}

/// A name defined while a commit in flight holds back what the catalog shows
/// is not defined a second time before that commit ends: the second, another
/// definition, is refused by type at once, and the first stands.
/// Bug prevented: the existence check does not see the first definition yet,
/// so the second would take its place.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_name_defined_beside_a_held_fold_is_not_defined_twice() {
    let held = FoldHeld::new().await;
    let svc = &held.svc;
    let (errand, made) = define_beside(&held).await;

    let refused = svc
        .create_label(Request::new(label("Errand", &[])))
        .await
        .expect_err("the label is defined");
    assert_refused_by_type(&refused);
    let refused = svc
        .create_edge_type(Request::new(follows(false)))
        .await
        .expect_err("the edge type is defined");
    assert_refused_by_type(&refused);

    let (svc, _dir) = held.release();
    let errand = errand
        .await
        .expect("the call ends")
        .expect("the first label")
        .into_inner();
    let made = made
        .await
        .expect("the call ends")
        .expect("the first edge type")
        .into_inner();
    let stands = stored(&svc, "Errand").expect("defined");
    assert_eq!(stands.schema_revision, errand.schema_revision);
    assert_eq!(stands.implies(), ["Thing"]);
    let types = svc
        .list_edge_types(Request::new(schema::ListEdgeTypesRequest {}))
        .await
        .expect("list")
        .into_inner()
        .edge_types;
    assert_eq!(types, [made]);
}

/// Of two calls defining one name at once, one makes it and the other is
/// refused by type, wherever the two met; the one made stands.
/// Bug prevented: definitions no longer exclude each other through the
/// database's lock, so the loser may meet the winner only at its commit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn of_two_definitions_at_once_one_is_made() {
    fn one_made<T: std::fmt::Debug>(
        one: Result<tonic::Response<T>, tonic::Status>,
        other: Result<tonic::Response<T>, tonic::Status>,
    ) -> T {
        match (one, other) {
            (Ok(made), Err(refused)) | (Err(refused), Ok(made)) => {
                assert_refused_by_type(&refused);
                made.into_inner()
            }
            both => panic!("one is made and one refused: {both:?}"),
        }
    }

    let (svc, _dir) = service();
    let (one, other) = tokio::join!(
        svc.create_label(Request::new(label("Errand", &[]))),
        svc.create_label(Request::new(label("Errand", &["Thing"]))),
    );
    let made = one_made(one, other);
    let stands = stored(&svc, "Errand").expect("defined");
    assert_eq!(stands.schema_revision, made.schema_revision);
    assert_eq!(stands.implies(), made.implies);

    let (one, other) = tokio::join!(
        svc.create_edge_type(Request::new(follows(true))),
        svc.create_edge_type(Request::new(follows(false))),
    );
    let made = one_made(one, other);
    let types = svc
        .list_edge_types(Request::new(schema::ListEdgeTypesRequest {}))
        .await
        .expect("list")
        .into_inner()
        .edge_types;
    assert_eq!(types, [made]);
}

/// A definition answers with what it defined, though the label was changed
/// between its proof putting it in force and the answer.
/// Bug prevented: the answer was looked up by name afterwards, so it was the
/// later change's definition, or an internal error after a success.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_definition_answers_with_its_own_after_a_later_change() {
    let (svc, _dir) = service();
    let (changed, own) = channel();
    let database = Arc::clone(svc.database());
    // Runs once the proof has concluded, before anyone waiting for it is
    // told.
    *coordinode_query::index::lifecycle::AFTER_CERTIFICATION.lock() = Some(Box::new(move || {
        let database = database.read();
        let errand = || {
            database
                .label_schemas()
                .expect("schemas")
                .into_iter()
                .find(|s| s.name == "Errand")
                .expect("defined")
        };
        let own = errand();
        let mut next = own.clone();
        next.add_property(PropertyDef::new("due", PropertyType::Int));
        database
            .publish_schema(SchemaPackage {
                labels: vec![LabelDeclaration {
                    schema: next,
                    intent: Intent::Change {
                        expected_revision: own.schema_revision,
                    },
                }],
                ..SchemaPackage::default()
            })
            .expect("the later change");
        changed
            .send((own.schema_revision, errand().schema_revision))
            .expect("the test takes it");
    }));

    let defined = svc
        .create_label(Request::new(label("Errand", &[])))
        .await
        .expect("defined")
        .into_inner();
    let (own, later) = own.recv_timeout(PATIENCE).expect("changed");
    assert!(later > own, "the later change is a revision of its own");
    assert_eq!(defined.schema_revision, own);
    assert_eq!(
        defined
            .properties
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["title"]
    );
}

/// A definition whose client leaves while it is being proved stops waiting,
/// and so does a wait for that proof; the definition stands and its proof goes
/// on to put it in force.
/// Bug prevented: the wait for a proof heard nothing of the client, and kept
/// its thread until the proof or the wait's own end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_leaving_the_proof_leaves_it_running() {
    let (svc, _dir) = service();
    let (reached, resume) = hold_next_proof();
    let defining = ServedApart::new({
        let svc = Arc::clone(&svc);
        async move {
            let answered = svc.create_label(Request::new(label("Errand", &[]))).await;
            panic!("answered with the proof held: {answered:?}");
        }
    });
    reached
        .recv_timeout(PATIENCE)
        .expect("the proof is reached");
    defining.client_leaves().await;

    let operation = stored(&svc, "Errand")
        .expect("published")
        .candidate()
        .expect("still being proved")
        .operation
        .as_raw();
    let awaited = move |wait: Duration| {
        Request::new(schema::AwaitSchemaRequest {
            operations: vec![operation],
            wait: Some(prost_types::Duration::try_from(wait).expect("a wait")),
        })
    };
    let (started, waits) = channel();
    let waiting = ServedApart::new({
        let svc = Arc::clone(&svc);
        async move {
            started.send(()).expect("the test waits");
            let answered = svc.await_schema(awaited(PATIENCE * 10)).await;
            panic!("answered with the proof held: {answered:?}");
        }
    });
    waits.recv_timeout(PATIENCE).expect("the wait started");
    waiting.client_leaves().await;

    resume.send(()).expect("the proof is held");
    let ready = svc
        .await_schema(awaited(PATIENCE))
        .await
        .expect("await")
        .into_inner();
    assert_eq!(
        ready.operations[0].state,
        schema::SchemaReadinessState::Ready as i32,
        "{ready:?}"
    );
    let stands = stored(&svc, "Errand").expect("defined");
    assert!(stands.candidate().is_none(), "{stands:?}");
}

/// A definition whose time runs out while someone else has the database to
/// themselves ends then, though it has committed; the definition stands.
/// Bug prevented: the lock for the answer was waited for without an end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_does_not_outwait_the_call() {
    let (svc, _dir) = service();
    let (reached, resume) = hold_next_proof();
    let mut request = Request::new(label("Errand", &[]));
    request.set_timeout(Duration::from_secs(2));
    let defining = tokio::spawn({
        let svc = Arc::clone(&svc);
        async move { svc.create_label(request).await }
    });
    reached
        .recv_timeout(PATIENCE)
        .expect("the proof is reached");

    let database = Arc::clone(svc.database());
    let (locked, taken) = channel();
    let (release, released) = channel::<()>();
    let holder = std::thread::spawn(move || {
        let exclusive = database.write();
        locked.send(()).expect("the test waits");
        released.recv().unwrap_or_default();
        drop(exclusive);
    });
    taken
        .recv_timeout(PATIENCE)
        .expect("the call holds the database while it is proved");
    resume.send(()).expect("the proof is held");

    let answered = tokio::time::timeout(PATIENCE, defining).await;
    release.send(()).expect("the holder waits");
    holder.join().expect("the holder ends");
    let refused = answered
        .expect("the call went on past its end")
        .expect("the call ends")
        .expect_err("the database was taken past the call's end");
    assert_eq!(refused.code(), tonic::Code::DeadlineExceeded, "{refused:?}");
    assert!(stored(&svc, "Errand").is_some(), "it had committed");
}

/// A publication cancelled while it waits for the database, its fold gone
/// through, publishes nothing once it has the database.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publication_cancelled_while_it_waits_for_the_database_publishes_nothing() {
    let held = FoldHeld::new().await;
    let chore = held.chore;
    let parsed = ParsedPublication::from_proto(chore_implies_thing(chore)).expect("a request");
    let database = Arc::clone(held.svc.database());
    let cancel = CancelFlag::new();
    // Asked right before each attempt takes the database.
    let (attempt, attempts) = channel();
    let publishing = std::thread::spawn({
        let cancel = cancel.clone();
        move || {
            publish_here(
                &database,
                ActingContext::Trusted,
                parsed,
                &ChangeBounds {
                    decides: &|| {
                        attempt.send(()).unwrap_or_default();
                        Ok(())
                    },
                    deadline: None,
                    cancel: &cancel,
                },
            )
        }
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");
    attempts.recv_timeout(PATIENCE).expect("the first attempt");

    let database = Arc::clone(held.svc.database());
    let (svc, _dir) = {
        let exclusive = database.try_write_for(PATIENCE).expect("the database");
        let released = held.release();
        attempts.recv_timeout(PATIENCE).expect("the second attempt");
        cancel.cancel();
        drop(exclusive);
        released
    };
    let answered = publishing.join().expect("the call ends");
    assert!(
        matches!(answered, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{answered:?}"
    );
    let stands = stored(&svc, "Chore").expect("Chore");
    assert_eq!(stands.schema_revision, chore);
    assert!(
        stands.implies().is_empty() && stands.candidate().is_none(),
        "{stands:?}"
    );
}

/// A publication that may no longer be made when its wait ends publishes
/// nothing: cancelled or out of time it ends with the fold still held back,
/// and one whose member stopped deciding meanwhile is refused at its next
/// attempt. The same change is then published at the revision it was asked
/// at.
/// Bug prevented: only the first attempt was admitted; the one made after the
/// wait went through whatever had happened meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publication_given_up_during_the_wait_publishes_nothing() {
    #[derive(Debug, PartialEq, Clone, Copy)]
    enum Ends {
        Cancelled,
        OutOfTime,
        LeadMoved,
    }
    for ends in [Ends::Cancelled, Ends::OutOfTime, Ends::LeadMoved] {
        let held = FoldHeld::new().await;
        let parsed =
            ParsedPublication::from_proto(chore_implies_thing(held.chore)).expect("a request");
        let database = Arc::clone(held.svc.database());
        let cancel = CancelFlag::new();
        let leads = Arc::new(AtomicBool::new(true));
        let publishing = std::thread::spawn({
            let (cancel, leads) = (cancel.clone(), Arc::clone(&leads));
            move || {
                publish_here(
                    &database,
                    ActingContext::Trusted,
                    parsed,
                    &ChangeBounds {
                        decides: &|| match leads.load(Ordering::Acquire) {
                            true => Ok(()),
                            false => Err(DatabaseError::NotLeader { leader_id: Some(2) }),
                        },
                        deadline: (ends == Ends::OutOfTime)
                            .then(|| Instant::now() + Duration::from_secs(1)),
                        cancel: &cancel,
                    },
                )
            }
        });
        held.waits.recv_timeout(PATIENCE).expect("it waits");

        let chore = held.chore;
        let (answered, (svc, _dir)) = match ends {
            Ends::LeadMoved => {
                leads.store(false, Ordering::Release);
                let released = held.release();
                (publishing.join().expect("the call ends"), released)
            }
            Ends::Cancelled | Ends::OutOfTime => {
                if ends == Ends::Cancelled {
                    cancel.cancel();
                }
                let answered = publishing.join().expect("the call ends");
                held.assert_chore_untouched();
                (answered, held.release())
            }
        };
        let expected = match ends {
            Ends::Cancelled => {
                matches!(answered, Err(DatabaseError::Budget(BudgetStop::Cancelled)))
            }
            Ends::OutOfTime => {
                matches!(answered, Err(DatabaseError::Budget(BudgetStop::Deadline)))
            }
            Ends::LeadMoved => {
                matches!(
                    answered,
                    Err(DatabaseError::NotLeader { leader_id: Some(2) })
                )
            }
        };
        assert!(expected, "{ends:?}: {answered:?}");

        let published = svc
            .publish_schema(Request::new(chore_implies_thing(chore)))
            .await
            .expect("still at the revision it was asked at")
            .into_inner();
        assert!(published.committed, "{ends:?}");
    }
}
