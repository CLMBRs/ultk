//! Semantics-first enumeration of the expressions of a grammar: for every meaning expressible by the grammar, find an
//! expression of minimal cost that expresses it.
//!
//! This is a Rust port of the enumerators in ULTK's Python module `ultk.language.grammar.enumeration`, which explains
//! the algorithms in detail.  A [`Grammar`] gives the syntax of expressions, a [`Semantics`] gives their meanings, and
//! an [`AdditiveCostEnumerator`] finds minimal expressions in order of cost.
//!
//! # Examples
//!
//! The Boolean functions of two variables, and their shortest formulas:
//!
//! ```
//! use ultk_enumeration::{AdditiveCostEnumerator, ClosureSemantics, EnumeratorOptions, Grammar};
//!
//! let mut grammar = Grammar::new("bool");
//! let boolean = grammar.start();
//! let and = grammar.add_rule("and", boolean, &[boolean, boolean]).expect("a new rule");
//! let not = grammar.add_rule("not", boolean, &[boolean]).expect("a new rule");
//! let p = grammar.add_rule("p", boolean, &[]).expect("a new rule");
//! let q = grammar.add_rule("q", boolean, &[]).expect("a new rule");
//!
//! // A meaning is a truth table: one bit for each of the 4 assignments to (p, q).
//! let mut semantics: ClosureSemantics<u8> = ClosureSemantics::new(&grammar);
//! semantics.set_rule(and, |children: &[&u8]| children[0] & children[1]);
//! semantics.set_rule(not, |children: &[&u8]| !children[0] & 0b1111);
//! semantics.set_terminal(p, || 0b1100);
//! semantics.set_terminal(q, || 0b1010);
//!
//! let mut enumerator =
//!     AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
//!         .expect("valid options");
//! enumerator.run(ultk_enumeration::UNBOUNDED).expect("no evaluation errors");
//! assert!(enumerator.is_saturated());
//! // all 16 Boolean functions of two variables are expressible with `and` and `not`
//! assert_eq!(enumerator.num_meanings(boolean), 16);
//! ```

mod additive_cost_enumerator;
mod closure_semantics;
mod grammar;
mod semantics;

pub use additive_cost_enumerator::{
    AdditiveCostEnumerator, Cost, EnumeratorError, EnumeratorOptions, ErrorHandling, MeaningId,
    State, Target, UNBOUNDED,
};
pub use closure_semantics::ClosureSemantics;
pub use grammar::{Grammar, GrammarError, Rule, RuleId, SymbolId};
pub use semantics::{EvalError, Semantics};
