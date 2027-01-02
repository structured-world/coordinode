//! What a value identifies, as far as a plan tells it from where the
//! statement takes the value.
//!
//! A node in a list is its id and a relationship of a path is a map: neither
//! can be told from a number or a map the statement wrote by looking at it.

use std::sync::Arc;

/// What a value identifies. Cheap to clone: what is inside is shared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// NULL: it may stand for anything.
    Nothing,
    /// Nothing beside itself: a value of the statement's own or a stored one.
    Value,
    /// A node, by its id.
    Node,
    /// A node a row binds, which is taken out of it together with the version
    /// it binds: found while the expression is evaluated.
    BoundNode,
    /// A relationship, by the map `relationships(p)` makes of it.
    Relationship,
    /// A list, each element of which is this.
    List(Arc<Origin>),
    /// A map, by its entries in written order.
    Map(Arc<[(String, Origin)]>),
    /// Not the same every time, or not for every element: told while the
    /// expression is evaluated.
    Differs,
}

impl Origin {
    /// A list of `element`s.
    pub fn list_of(element: Self) -> Self {
        Self::List(Arc::new(element))
    }

    /// Whether a node or a relationship is in it, or may be.
    pub fn holds_entity(&self) -> bool {
        match self {
            Self::Nothing | Self::Value => false,
            Self::Node | Self::BoundNode | Self::Relationship | Self::Differs => true,
            Self::List(element) => element.holds_entity(),
            Self::Map(entries) => entries.iter().any(|(_, entry)| entry.holds_entity()),
        }
    }

    /// Whether the plan alone tells all of it.
    pub fn is_settled(&self) -> bool {
        match self {
            Self::BoundNode | Self::Differs => false,
            Self::List(element) => element.is_settled(),
            Self::Map(entries) => entries.iter().all(|(_, entry)| entry.is_settled()),
            _ => true,
        }
    }

    /// Whether the plan tells everything in it apart, if not the versions the
    /// nodes among it are bound in.
    pub fn is_known(&self) -> bool {
        match self {
            Self::Differs => false,
            Self::List(element) => element.is_known(),
            Self::Map(entries) => entries.iter().all(|(_, entry)| entry.is_known()),
            _ => true,
        }
    }

    /// What is known of a value that is either this or `other`.
    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::Nothing, known) | (known, Self::Nothing) => known,
            (one, other) if one == other => one,
            (Self::Node, Self::BoundNode) | (Self::BoundNode, Self::Node) => Self::BoundNode,
            (Self::List(one), Self::List(other)) => {
                Self::list_of(Self::clone(&one).or(Self::clone(&other)))
            }
            (one, other) if one.holds_entity() || other.holds_entity() => Self::Differs,
            _ => Self::Value,
        }
    }

    /// What an element of it is.
    pub fn element(&self) -> Self {
        match self {
            Self::List(element) => Self::clone(element),
            Self::Nothing | Self::Differs => self.clone(),
            _ => Self::Value,
        }
    }

    /// What its entry `key` is.
    pub fn entry(&self, key: &str) -> Self {
        match self {
            // The last of equal keys is the one a map keeps.
            Self::Map(entries) => entries
                .iter()
                .rev()
                .find(|(name, _)| name == key)
                .map_or(Self::Nothing, |(_, entry)| entry.clone()),
            Self::Differs => Self::Differs,
            _ => Self::Value,
        }
    }
}

/// What the plan tells of the value of an expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Told {
    /// What the value identifies.
    pub origin: Origin,
    /// The same of the expressions it is made of, in the order its evaluation
    /// takes them; none where `origin` is settled, or a variable's.
    pub parts: Vec<Told>,
    /// Whether a later expression asks for a part of the node or relationship
    /// it is by the name a projection computing it gives it.
    pub asked: bool,
    /// Whether a later clause changes it by that name.
    pub changed: bool,
}

impl Told {
    /// `origin`, with nothing told of what the value is made of.
    pub fn of(origin: Origin) -> Self {
        Self {
            origin,
            parts: Vec::new(),
            asked: false,
            changed: false,
        }
    }

    /// `origin` of a value made of `parts`, which are kept where it is not
    /// settled.
    pub fn made_of(origin: Origin, parts: Vec<Self>) -> Self {
        let parts = if origin.is_settled() {
            Vec::new()
        } else {
            parts
        };
        Self {
            origin,
            parts,
            asked: false,
            changed: false,
        }
    }
}

/// Which nodes a clause that changes what its rows bind finds by which names,
/// as far as the plan tells. The default is that of a clause of nodes alone,
/// no two names of which bind one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeNames {
    /// The names its rows may bind nodes by; none unless there are several, of
    /// which two may bind one node.
    pub several: Vec<String>,
    /// Those of these names, and of the ones it changes, that do not bind a
    /// node in every row.
    pub told_by_row: Vec<ToldByRow>,
}

/// A name that binds a node only in the rows that tell so beside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToldByRow {
    /// The name.
    pub name: String,
    /// The column telling it, which no name of a statement can be.
    pub kinds: String,
}

#[cfg(test)]
mod tests;
