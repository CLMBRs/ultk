//! C-RASP programs (Yang & Chiang 2024, "Counting Like Transformers") as a grammar, with a fast semantics for
//! enumerating them with [`ultk_enumeration`].
//!
//! This is a port of ULTK's Python example in `src/examples/crasp`: [`crasp_grammar`] builds the same grammar, and
//! [`CraspSemantics`] computes the same values as its `PackedCRASPRepresentation`, at every prefix of all strings up to
//! some length (see [`PrefixTree`]).  So enumeration finds the same programs, in the same order.
//!
//! # Examples
//!
//! ```
//! use ultk_crasp::{CraspSemantics, PrefixTree, crasp_grammar};
//! use ultk_enumeration::{AdditiveCostEnumerator, EnumeratorOptions};
//!
//! let grammar = crasp_grammar(&['a', 'b']);
//! let semantics = CraspSemantics::new(&grammar, PrefixTree::new(&['a', 'b'], 6))
//!     .expect("a C-RASP grammar");
//! let mut enumerator = AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
//!     .expect("valid options");
//! enumerator.run(8).expect("no evaluation errors");
//! let programs = enumerator.grammar().start();
//! // 71 distinct languages (over strings up to length 6) have programs with at most 8 nodes
//! assert_eq!(enumerator.num_meanings(programs), 71);
//! ```

mod bits;
mod counts;
mod crasp_semantics;
mod prefix_tree;

pub use bits::Bits;
pub use counts::{Counts, Extremum};
pub use crasp_semantics::{CraspSemantics, CraspValue, UnknownRuleError, crasp_grammar};
pub use prefix_tree::PrefixTree;
