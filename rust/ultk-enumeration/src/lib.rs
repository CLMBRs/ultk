//! Semantics-first enumeration of the expressions of a grammar: for every meaning expressible by the grammar, find an
//! expression of minimal cost that expresses it.
//!
//! This is a Rust port of the enumerators in ULTK's Python module `ultk.language.grammar.enumeration`, which explains
//! the algorithms in detail.  A [`Grammar`] gives the syntax of expressions, a [`Semantics`] gives their meanings, and
//! an [`AdditiveCostEnumerator`] finds minimal expressions in order of cost.  For most domains,
//! [`ClosureGrammar`] and the [`rule!`] macro define both at once, one rule at a time.
//!
//! # Examples
//!
//! The Boolean functions of two variables, and their shortest formulas:
//!
//! ```
//! use ultk_enumeration::{AdditiveCostEnumerator, ClosureGrammar, EnumeratorOptions, rule};
//!
//! // A meaning is a truth table: one bit for each of the 4 assignments to (p, q).
//! let (grammar, semantics) = ClosureGrammar::from_rules(
//!     "bool",
//!     [
//!         rule!("and": bool, bool -> bool, |p, q| p & q),
//!         rule!("not": bool -> bool, |p| !p & 0b1111),
//!         rule!("p": -> bool, || 0b1100_u8),
//!         rule!("q": -> bool, || 0b1010_u8),
//!     ],
//! )
//! .expect("distinct rule names");
//!
//! let mut enumerator =
//!     AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
//!         .expect("valid options");
//! enumerator.run(ultk_enumeration::UNBOUNDED).expect("no evaluation errors");
//! assert!(enumerator.is_saturated());
//! // all 16 Boolean functions of two variables are expressible with `and` and `not`
//! let formulas = enumerator.grammar().start();
//! assert_eq!(enumerator.num_meanings(formulas), 16);
//! ```

mod additive_cost_enumerator;
mod closure_grammar;
mod closure_semantics;
mod grammar;
mod rule_macro;
mod semantics;

pub use additive_cost_enumerator::{
    AdditiveCostEnumerator, Cost, EnumeratorError, EnumeratorOptions, ErrorHandling, MeaningId,
    State, Target, UNBOUNDED,
};
pub use closure_grammar::{ClosureGrammar, RuleDefinition};
pub use closure_semantics::ClosureSemantics;
pub use grammar::{Grammar, GrammarError, Rule, RuleId, SymbolId};
pub use semantics::{EvalError, Semantics};
