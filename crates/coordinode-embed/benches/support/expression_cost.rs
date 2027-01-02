//! The statements of the expression cost benches: lists collected from nodes
//! or given as a parameter, then measured, sliced and grouped. Every one
//! answers with a single number, so what is measured is what it holds on the
//! way and not what it returns. The number of items and the size of each vary
//! apart.

use std::collections::HashMap;

use coordinode_core::budget::BudgetStop;
use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, DatabaseError};
use coordinode_query::executor::Row;

/// Items a statement goes over, and the bytes of text in each.
pub const SHAPES: [(usize, usize); 4] =
    [(1_000, 16), (1_000, 1_024), (10_000, 16), (10_000, 1_024)];

/// The highest limit a statement can be given.
pub const ALL: u64 = 4 << 30;

/// What is run, and what it says of `items` items.
pub struct Case {
    pub label: &'static str,
    query: &'static str,
    answer: fn(usize) -> usize,
}

pub const CASES: [Case; 7] = [
    Case {
        label: "collect, size",
        query: "MATCH (n:Item) WITH collect(n.text) AS all RETURN size(all) AS n",
        answer: |items| items,
    },
    Case {
        label: "collect, slice",
        query: "MATCH (n:Item) WITH collect(n.text) AS all RETURN size(all[0..10]) AS n",
        answer: |_| 10,
    },
    Case {
        label: "collect distinct",
        query: "MATCH (n:Item) WITH collect(DISTINCT n.text) AS all RETURN size(all) AS n",
        answer: |items| items,
    },
    Case {
        label: "two lists a group",
        query: "MATCH (n:Item) WITH n.part AS part, collect(n.text) AS a, collect(n.at) AS b \
                RETURN sum(size(a) + size(b)) AS n",
        answer: |items| 2 * items,
    },
    Case {
        label: "size of a parameter",
        query: "RETURN size($texts) AS n",
        answer: |items| items,
    },
    Case {
        label: "slice of a parameter",
        query: "RETURN size($texts[0..10]) AS n",
        answer: |_| 10,
    },
    Case {
        label: "rows of a parameter",
        query: "UNWIND $texts AS t WITH t WHERE t IS NOT NULL RETURN count(t) AS n",
        answer: |items| items,
    },
];

/// The text of item `at`, `bytes` long and like no other's.
fn text(at: usize, bytes: usize) -> String {
    format!("{at:0>bytes$}")
}

/// A database of `items` nodes in ten parts, and the same texts as a list.
pub fn open(dir: &std::path::Path, (items, bytes): (usize, usize)) -> (Database, Value) {
    let mut db = Database::open(dir).expect("open");
    let texts = Value::Array(
        (0..items)
            .map(|at| Value::String(text(at, bytes)))
            .collect(),
    );
    db.set_query_memory_limit(ALL).expect("limit");
    db.execute_cypher_with_params(
        "UNWIND range(0, size($texts) - 1) AS at \
         CREATE (:Item {at: at, part: at % 10, text: $texts[at]})",
        HashMap::from([("texts".to_string(), texts.clone())]),
    )
    .expect("seed");
    (db, texts)
}

impl Case {
    /// The parameters of a run, copied outside what is measured: none for a
    /// statement that names none, which would check and free them unread.
    pub fn given(&self, texts: &Value) -> Option<HashMap<String, Value>> {
        self.query
            .contains("$texts")
            .then(|| HashMap::from([("texts".to_string(), texts.clone())]))
    }

    /// Run it. A refusal for want of memory is the only other outcome.
    pub fn run(
        &self,
        db: &mut Database,
        given: Option<HashMap<String, Value>>,
    ) -> Option<Vec<Row>> {
        let ran = match given {
            Some(given) => db.execute_cypher_with_params(self.query, given),
            None => db.execute_cypher(self.query),
        };
        match ran {
            Ok(rows) => Some(rows),
            Err(DatabaseError::Budget(BudgetStop::Memory { .. })) => None,
            Err(e) => panic!("{}: {e}", self.label),
        }
    }

    /// Whether `rows` is the one row it answers of `items` items.
    pub fn check(&self, items: usize, rows: &[Row]) {
        let expected = i64::try_from((self.answer)(items)).expect("small");
        let [row] = rows else {
            panic!("{}: {} rows", self.label, rows.len());
        };
        assert_eq!(row.get("n"), Some(&Value::Int(expected)), "{}", self.label);
    }
}
