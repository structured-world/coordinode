//! A local copy of the `Account` nodes, kept current by an ordinary watch.
//!
//! The watch is a read: it names what it follows and registers nothing on
//! the server. It is opened before the copy reads its baseline, and the
//! baseline is a linearizable read: it sees every write answered before it
//! began, so everything before the watch's start is in it, and a write
//! racing it is in it, arrives on the watch, or both. Each batch refreshes
//! the nodes it touched from their state at or after the batch's last
//! commit, a deletion included. The copy is published together with the
//! cursor it is current through, and only once the refresh succeeded; a
//! reader stopped after a batch arrived but before it published reopens from
//! the published cursor and receives that batch again.
//!
//! ```bash
//! COORDINODE_ENDPOINT=http://localhost:7080 cargo run --bin watch
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

use coordinode_client::subscription::{
    ChangeAction, ChangeBatch, ChangeTarget, Cursor, SubscribeOptions, Subscription,
};
use coordinode_client::{CausalToken, ClientError, CoordinodeClient, Value};

/// The copy a reader serves: email by node id, and the cursor of the last
/// batch whose effects it holds.
#[derive(Debug, Clone)]
struct Published {
    accounts: BTreeMap<u64, String>,
    through: Cursor,
}

/// What the copy follows: the cursor binds it, so a reopen names the same.
fn interest() -> SubscribeOptions {
    SubscribeOptions::watch().labels(["Account"])
}

const EVERY_ACCOUNT: &str = "MATCH (a:Account) RETURN id(a) AS id, a.email AS email";

async fn connect(endpoint: &str) -> Result<CoordinodeClient, ClientError> {
    CoordinodeClient::builder(endpoint.to_owned())
        .namespace("default")
        .build()
        .await
}

fn accounts_of(rows: &[HashMap<String, Value>]) -> BTreeMap<u64, String> {
    rows.iter()
        .filter_map(|row| match (row.get("id"), row.get("email")) {
            (Some(Value::Int(id)), Some(Value::String(email))) => {
                Some((u64::try_from(*id).ok()?, email.clone()))
            }
            _ => None,
        })
        .collect()
}

/// What a batch changes in the copy, prepared before anything is published.
enum Change {
    /// The label's whole scope moved: the copy is replaced.
    Replace(BTreeMap<u64, String>),
    /// The touched accounts: the email of each still an account, `None` for
    /// one gone. Empty for a batch that only moves the cursor.
    Keys(Vec<(u64, Option<String>)>),
}

/// The change `batch` makes, read at or after its last commit: an account
/// that no longer exists, or no longer is one, leaves the copy. Reading the
/// state rather than decoding each event keeps the copy right whatever
/// happened to a node in between. A read the server cannot serve at that
/// bound fails, and nothing is published.
async fn refresh(
    reader: &mut CoordinodeClient,
    batch: &ChangeBatch,
) -> Result<Change, ClientError> {
    // Every later read of the reader sees the batch's commits.
    if let Some(last) = batch.units.iter().map(|unit| unit.commit_ts).max() {
        reader.advance_causal_bookmark(CausalToken::from(last));
    }
    let mut touched = BTreeSet::new();
    for event in batch.units.iter().flat_map(|unit| &unit.events) {
        match (&event.action, &event.target) {
            // What a type implies changed: nodes moved in or out of the
            // label with no event of their own. Read it all again.
            (ChangeAction::ScopeChange | ChangeAction::Drop, _) => {
                let rows = reader.execute_cypher(EVERY_ACCOUNT).await?;
                return Ok(Change::Replace(accounts_of(&rows)));
            }
            (_, Some(ChangeTarget::Node { node_id, .. })) => {
                touched.insert(*node_id);
            }
            _ => {}
        }
    }
    let mut keys = Vec::with_capacity(touched.len());
    for id in touched {
        let Ok(param) = i64::try_from(id) else {
            continue;
        };
        // A point read by id.
        let rows = reader
            .execute_cypher_with_params(
                "MATCH (a:Account) WHERE id(a) = $id RETURN a.email AS email LIMIT 1",
                HashMap::from([("id".to_owned(), Value::Int(param))]),
            )
            .await?;
        let email = match rows.first().and_then(|row| row.get("email")) {
            Some(Value::String(email)) => Some(email.clone()),
            _ => None,
        };
        keys.push((id, email));
    }
    Ok(Change::Keys(keys))
}

/// Read batches into `copy` until `done` holds for its accounts. A batch is
/// published, with its cursor, only once its refresh succeeded: a failed
/// one leaves the copy and its cursor as they were.
async fn follow(
    watch: &mut Subscription,
    reader: &mut CoordinodeClient,
    copy: &mut Published,
    done: impl Fn(&BTreeMap<u64, String>) -> bool,
) -> Result<(), ClientError> {
    while !done(&copy.accounts) {
        let batch = tokio::time::timeout(Duration::from_secs(30), watch.next())
            .await
            .expect("the watch delivers the writes")?
            .ok_or(ClientError::SessionClosed)?;
        match refresh(reader, &batch).await? {
            Change::Replace(accounts) => copy.accounts = accounts,
            Change::Keys(keys) => {
                for (id, email) in keys {
                    match email {
                        Some(email) => copy.accounts.insert(id, email),
                        None => copy.accounts.remove(&id),
                    };
                }
            }
        }
        copy.through = batch.cursor;
    }
    Ok(())
}

fn emails(accounts: &BTreeMap<u64, String>) -> BTreeSet<&str> {
    accounts.values().map(String::as_str).collect()
}

#[tokio::main]
async fn main() -> Result<(), ClientError> {
    let endpoint =
        std::env::var("COORDINODE_ENDPOINT").unwrap_or_else(|_| "http://localhost:7080".into());
    let mut watcher = connect(&endpoint).await?;
    let mut reader = connect(&endpoint).await?;
    let mut writer = connect(&endpoint).await?;

    // An account written before the watch opens, which the watch never
    // delivers: only the baseline holds it.
    writer
        .execute_cypher("MERGE (:Account {email: 'first@example.com'})")
        .await?;

    // Open first: the start cursor arrives before any event.
    let mut watch = watcher.subscribe(interest()).await?;
    let start = watch.start().clone();

    // The baseline, with a write racing it.
    let (baseline, raced) = tokio::join!(
        reader.execute_linearizable_read(EVERY_ACCOUNT, HashMap::new()),
        writer.execute_cypher("CREATE (:Account {email: 'race@example.com'})"),
    );
    raced?;
    let (rows, _) = baseline?;
    let mut copy = Published {
        accounts: accounts_of(&rows),
        through: start,
    };
    assert!(
        emails(&copy.accounts).contains("first@example.com"),
        "the baseline holds what was written before the watch"
    );

    // The raced account reaches the copy, from the baseline or the watch.
    follow(&mut watch, &mut reader, &mut copy, |a| {
        emails(a).contains("race@example.com")
    })
    .await?;

    // A new account and the deletion of the raced one reach the copy.
    writer
        .execute_cypher("CREATE (:Account {email: 'new@example.com'})")
        .await?;
    writer
        .execute_cypher("MATCH (a:Account {email: 'race@example.com'}) DETACH DELETE a")
        .await?;
    follow(&mut watch, &mut reader, &mut copy, |a| {
        emails(a).contains("new@example.com") && !emails(a).contains("race@example.com")
    })
    .await?;
    assert_eq!(
        emails(&copy.accounts),
        BTreeSet::from(["first@example.com", "new@example.com"]),
    );
    println!("current: {:?}", emails(&copy.accounts));

    // A batch arrives and the reader stops before publishing it.
    writer
        .execute_cypher("CREATE (:Account {email: 'late@example.com'})")
        .await?;
    let mut unpublished = copy.clone();
    follow(&mut watch, &mut reader, &mut unpublished, |a| {
        emails(a).contains("late@example.com")
    })
    .await?;
    drop((watch, unpublished));

    // Reopened from the published cursor, the batch arrives again.
    let mut watch = watcher
        .subscribe(interest().from(copy.through.clone()))
        .await?;
    follow(&mut watch, &mut reader, &mut copy, |a| {
        emails(a).contains("late@example.com")
    })
    .await?;
    assert_eq!(
        emails(&copy.accounts),
        BTreeSet::from(["first@example.com", "new@example.com", "late@example.com"]),
    );
    println!("redelivered after the stop: {:?}", emails(&copy.accounts));
    Ok(())
}
