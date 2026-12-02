//! What expressions mean: the interface between the enumerators and a domain.

use std::fmt;
use std::hash::Hash;

use crate::grammar::RuleId;

/// The meanings of the expressions of a grammar, computed compositionally: the meaning of an expression depends only
/// on its rule and on the meanings of its children.
///
/// This is the Rust counterpart of ULTK's `MeaningRepresentation`.  Each domain chooses how to represent meanings
/// (`Value`), e.g. as bit vectors over the referents of a universe; meanings of different symbols can be different
/// variants of an `enum`.  Two values must be equal if and only if they represent the same meaning, since the
/// enumerators keep one expression per distinct value of each symbol.
///
/// Implementations are told the [`RuleId`] of the rule to apply, so they are built for one
/// [`Grammar`](crate::Grammar).  [`ClosureSemantics`](crate::ClosureSemantics) is a ready-made implementation that
/// stores one closure per rule.
pub trait Semantics {
    /// A meaning.  `Default` gives an empty value that [`Semantics::apply_rule`] can overwrite.
    type Value: Clone + Default + Eq + Hash;

    /// Computes the meaning of a terminal rule.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`] if the meaning is undefined.
    fn evaluate_terminal(&self, rule: RuleId) -> Result<Self::Value, EvalError>;

    /// Computes the meaning of a rule applied to children with the given meanings, writing it into `output`.
    ///
    /// `output` holds an arbitrary earlier value (or the default value), whose memory can be reused: most candidate
    /// expressions turn out to have a meaning that is already known, so reusing memory avoids allocating for each one.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`] if the meaning is undefined (e.g. a result is out of range).
    fn apply_rule(
        &self,
        rule: RuleId,
        children: &[&Self::Value],
        output: &mut Self::Value,
    ) -> Result<(), EvalError>;
}

/// Why the meaning of an expression could not be computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalError {
    /// A result is too large to be represented.
    Overflow,
    /// The meaning is undefined for some other reason (e.g. division by zero).
    Undefined,
}

impl fmt::Display for EvalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Overflow => formatter.write_str("a result is too large to be represented"),
            EvalError::Undefined => formatter.write_str("the meaning is undefined"),
        }
    }
}

impl std::error::Error for EvalError {}
