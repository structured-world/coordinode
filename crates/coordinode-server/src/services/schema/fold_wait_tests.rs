//! Catalog calls that wait for the fold of an earlier change, held back by a
//! commit in flight: the database serves everyone else meanwhile, and a call
//! given up while it waits changes nothing once the fold goes through.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::txn::command::ActingContext;
use coordinode_embed::{Database, DatabaseError};
use parking_lot::RwLock;

use super::{ChangeBounds, ParsedPublication, SchemaServiceImpl, publish_here};
use crate::proto::v2::graph as schema;
use crate::proto::v2::graph::schema_service_server::SchemaService;
use crate::services::namespace::NamedRequest as Request;

/// How long a step that needs no fold may take before the test fails.
const PATIENCE: Duration = Duration::from_secs(20);

/// A type `name` implying `implies`.
fn label(name: &str, implies: &[&str]) -> schema::CreateLabelRequest {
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
struct FoldHeld {
    svc: Arc<SchemaServiceImpl>,
    /// The revision `Chore` stands at.
    chore: u64,
    /// Told when the first call to wait for the fold has parked.
    waits: Receiver<()>,
    end: Sender<()>,
    holder: std::thread::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl FoldHeld {
    async fn new() -> Self {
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
        svc.database()
            .read()
            .execute_cypher_shared(
                "ALTER NODE TYPE Task SET IMPLIES (Thing)",
                None,
                None,
                None,
                None,
            )
            .expect("alter");
        let (end, holder) = held.recv().expect("the commit in flight");

        let (parked, waits) = channel();
        *coordinode_query::index::lifecycle::ON_FOLD_WAIT.lock() =
            Some(Box::new(move || parked.send(()).unwrap_or_default()));
        Self {
            svc,
            chore,
            waits,
            end,
            holder,
            _dir: dir,
        }
    }

    /// The definition of `name`, when it has one.
    fn stored(&self, name: &str) -> Option<coordinode_core::schema::definition::LabelSchema> {
        self.svc
            .database()
            .read()
            .label_schemas()
            .expect("schemas")
            .into_iter()
            .find(|s| s.name == name)
    }

    /// Everything a call waiting for the fold leaves to others: the database
    /// exclusively, and a change that shares nothing with it.
    async fn assert_serves_others(&self) {
        assert!(
            self.svc.database().try_write_for(PATIENCE).is_some(),
            "the waiting call holds the database"
        );
        self.svc
            .create_edge_type(Request::new(schema::CreateEdgeTypeRequest {
                name: "FOLLOWS".to_string(),
                properties: vec![],
                temporal: false,
                discriminator: String::new(),
            }))
            .await
            .expect("a change that shares nothing");
    }

    /// End the commit in flight; the fold goes through.
    fn release(self) -> (Arc<SchemaServiceImpl>, tempfile::TempDir) {
        self.end.send(()).expect("the holder waits");
        self.holder.join().expect("the commit ends");
        (self.svc, self._dir)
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
    let chore = held.stored("Chore").expect("Chore");
    assert!(chore.implies().is_empty() && chore.candidate().is_none());

    let (_svc, _dir) = held.release();
    let published = publishing
        .await
        .expect("the call ends")
        .expect("publish")
        .into_inner();
    assert!(published.committed);
}

/// A definition waiting for a fold serves others as a publication does, and
/// one whose client went away meanwhile defines nothing.
/// Bug prevented: it held the database exclusively, and went on for a client
/// that had left.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_definition_whose_client_left_the_wait_defines_nothing() {
    let held = FoldHeld::new().await;
    let svc = Arc::clone(&held.svc);
    let defining = tokio::spawn(async move {
        svc.create_label(Request::new(label("Errand", &["Thing"])))
            .await
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");
    held.assert_serves_others().await;

    // The call's future is dropped before the fold may go through.
    defining.abort();
    let gone = defining.await.expect_err("the call was dropped");
    assert!(gone.is_cancelled(), "{gone:?}");

    let (svc, _dir) = held.release();
    // Refused as already defined had the dropped call gone on.
    let defined = svc
        .create_label(Request::new(label("Errand", &["Thing"])))
        .await
        .expect("nothing defined it")
        .into_inner();
    assert_eq!(defined.implies, ["Thing"]);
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
