use coordinode_core::graph::node::NodeRecord;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::label_id::LabelId;

use super::*;

const VALID_TO: u32 = 90;
const DELETED: u32 = 91;
const RATE: u32 = 1;
const FIELDS: TimelineFields = TimelineFields {
    valid_to: Some(VALID_TO),
    deleted: Some(DELETED),
};

fn version(rate: i64, valid_to: Option<i64>, deleted: bool) -> NodeRecord {
    let mut record = NodeRecord::new(LabelId::new(1).expect("label"));
    record.set(RATE, Value::Int(rate));
    if let Some(end) = valid_to {
        record.set(VALID_TO, Value::Int(end));
    }
    if deleted {
        record.set(DELETED, Value::Bool(true));
    }
    record
}

/// The state an independent per-instant model gives at `t`: the version
/// starting latest at or before `t`, if `t` is before its end.
fn model(versions: &[(i64, NodeRecord)], t: i64) -> PieceState {
    let Some((_, record)) = versions.iter().rev().find(|(vf, _)| *vf <= t) else {
        return PieceState::Absent;
    };
    let bounds = VersionBounds::of(record, FIELDS.valid_to, FIELDS.deleted);
    if bounds.valid_to.is_some_and(|end| end <= t) {
        return PieceState::Absent;
    }
    if bounds.deleted {
        PieceState::Deleted
    } else {
        PieceState::Positive(record.clone())
    }
}

/// Whether two piece states are one observable state.
fn same(a: &PieceState, b: &PieceState) -> bool {
    let raw = |s: &PieceState| match s {
        PieceState::Positive(r) => RawState::Positive(r.clone()),
        PieceState::Deleted => RawState::Deleted,
        PieceState::Absent => RawState::Absent,
    };
    same_state(&raw(a), &raw(b), FIELDS)
}

fn state_at(pieces: &[TimelinePiece], t: i64) -> PieceState {
    pieces
        .iter()
        .find(|p| p.from.is_none_or(|f| f <= t) && p.until.is_none_or(|u| t < u))
        .map(|p| p.state.clone())
        .expect("every instant is in one piece")
}

/// Pieces cover all of valid time without overlap or gap, and at every
/// instant agree with an independent per-instant model, over a timeline of
/// gaps, a deletion, an open end, a version ending before its own start and
/// signed (pre-epoch) boundaries.
#[test]
fn pieces_agree_with_a_per_instant_model() {
    let versions = vec![
        (-20, version(100, Some(-5), false)),
        (0, version(200, Some(10), false)),
        (10, version(200, None, false)),
        (30, version(0, Some(25), false)),
        (40, version(0, Some(60), true)),
        (70, version(300, None, false)),
    ];
    let pieces = pieces_of(versions.clone(), FIELDS);
    assert_eq!(pieces.first().map(|p| p.from), Some(None));
    assert_eq!(pieces.last().map(|p| p.until), Some(None));
    for pair in pieces.windows(2) {
        assert_eq!(pair[0].until, pair[1].from, "contiguous: {pieces:?}");
        assert!(
            !same(&pair[0].state, &pair[1].state),
            "merged when equal: {pieces:?}"
        );
    }
    for t in -40..100 {
        let (got, want) = (state_at(&pieces, t), model(&versions, t));
        assert!(same(&got, &want), "at {t}: {got:?} vs {want:?}");
    }
}

/// The coverage read from the versions in place is, at every instant, the
/// bounds and base of the positive piece holding it, and nothing where the
/// state is a deletion or nothing: a copy built from it covers exactly one
/// logical piece.
#[test]
fn covering_agrees_with_the_pieces() {
    let versions = vec![
        (-20, version(100, Some(-5), false)),
        (0, version(200, Some(10), false)),
        (10, version(200, None, false)),
        (30, version(0, Some(25), false)),
        (40, version(0, Some(60), true)),
        (70, version(300, None, false)),
    ];
    let pieces = pieces_of(versions.clone(), FIELDS);
    for t in -40..100 {
        let piece = pieces
            .iter()
            .find(|p| p.from.is_none_or(|f| f <= t) && p.until.is_none_or(|u| t < u))
            .expect("every instant is in one piece");
        let want = match (&piece.state, piece.base) {
            (PieceState::Positive(_), Some(base)) => Some(Coverage {
                from: piece.from,
                until: piece.until,
                base,
            }),
            _ => None,
        };
        assert_eq!(covering(&versions, t, FIELDS), want, "at {t}");
    }
}

/// Two versions with the same observable state meeting at a start are one
/// logical piece: a SET at an instant in the first is unbounded, not cut at
/// the storage boundary.
#[test]
fn a_boundary_that_changes_nothing_is_no_logical_end() {
    let versions = vec![
        (0, version(200, Some(10), false)),
        (10, version(200, None, false)),
    ];
    let pieces = pieces_of(versions, FIELDS);
    assert_eq!(end_at(&pieces, 5), StateEnd::Unbounded);
}

/// The data-model example: rate 100 until October and 200 thereafter; a SET
/// in May without a range meets a finite end, after October it is
/// unbounded; a deletion or absence at the instant is not positive.
#[test]
fn the_end_of_the_state_at_an_instant() {
    let versions = vec![
        (1, version(100, Some(10), false)),
        (10, version(200, None, false)),
    ];
    let pieces = pieces_of(versions, FIELDS);
    assert_eq!(end_at(&pieces, 5), StateEnd::Ends(10));
    assert_eq!(
        end_at(&pieces, 10),
        StateEnd::Unbounded,
        "half-open at the boundary"
    );
    assert_eq!(
        end_at(&pieces, 0),
        StateEnd::NotPositive,
        "before the first version"
    );

    let ended = pieces_of(vec![(1, version(100, Some(10), false))], FIELDS);
    assert_eq!(
        end_at(&ended, 5),
        StateEnd::Ends(10),
        "a finite period followed by absence"
    );
    let deleted = pieces_of(vec![(1, version(100, None, true))], FIELDS);
    assert_eq!(end_at(&deleted, 5), StateEnd::NotPositive);
}

/// Clipping keeps the pieces meeting the interval and cuts them at its ends;
/// each positive piece names the version it is read from.
#[test]
fn clipping_cuts_at_the_interval() {
    let versions = vec![
        (0, version(100, Some(10), false)),
        (20, version(200, None, false)),
    ];
    let pieces = clip(pieces_of(versions, FIELDS), Some(5), Some(25));
    assert_eq!(
        pieces
            .iter()
            .map(|p| (p.from, p.until, p.base))
            .collect::<Vec<_>>(),
        [
            (Some(5), Some(10), Some(0)),
            (Some(10), Some(20), None),
            (Some(20), Some(25), Some(20))
        ]
    );
}
