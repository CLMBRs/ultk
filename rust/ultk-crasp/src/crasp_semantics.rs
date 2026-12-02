//! The C-RASP grammar, and the semantics of its rules at every prefix of a universe of strings.

use std::fmt;
use std::mem;

use ultk_enumeration::{EvalError, Grammar, RuleId, Semantics};

use crate::bits::Bits;
use crate::counts::{Counts, Extremum};
use crate::prefix_tree::PrefixTree;

/// The meaning of a C-RASP operation or program: its values at every prefix (or, for a program, whether it accepts each
/// string).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CraspValue {
    /// No value yet: a placeholder that [`CraspSemantics`] overwrites.
    #[default]
    Empty,
    /// The values of a Boolean-valued operation, one bit per prefix.
    Booleans(Bits),
    /// The values of a count-valued operation, one integer per prefix.
    Counts(Counts),
    /// Whether a program accepts each string, one bit per string.
    Acceptance(Bits),
}

impl CraspValue {
    /// The number of bytes of memory used by the value's contents (not counting this enum).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            CraspValue::Empty => 0,
            CraspValue::Booleans(bits) | CraspValue::Acceptance(bits) => bits.heap_bytes(),
            CraspValue::Counts(counts) => counts.heap_bytes(),
        }
    }
}

/// A C-RASP operation (Definition 3.1 of Yang & Chiang 2024), or `accept`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// `accept(P)`: whether `P` is true at the last position of each string.
    Accept,
    /// `Q_a`: whether the symbol at each position is the symbol at this position in the alphabet.
    SymbolIs(usize),
    /// `not(P)`.
    Not,
    /// `and(P1, P2)`.
    And,
    /// `<=(C1, C2)`.
    LessEqual,
    /// `true`.
    True,
    /// `#(P)`: the number of positions up to each position at which `P` is true.
    Count,
    /// `?(P, C1, C2)`: `C1` where `P` is true, and `C2` elsewhere.
    Conditional,
    /// `+(C1, C2)`.
    Add,
    /// `-(C1, C2)`.
    Subtract,
    /// `min(C1, C2)`.
    Minimum,
    /// `max(C1, C2)`.
    Maximum,
    /// `1`.
    One,
}

/// Builds the C-RASP grammar over an alphabet, with the same symbols, rule names and rule order as
/// `build_crasp_grammar` in ULTK's `src/examples/crasp/grammar.py`.
///
/// Its symbols are `bool` (programs, the start symbol), `Booleans` (Boolean-valued operations) and `Counts`
/// (count-valued operations).
#[must_use]
pub fn crasp_grammar(alphabet: &[char]) -> Grammar {
    let mut grammar = Grammar::new("bool");
    let program = grammar.start();
    let booleans = grammar.symbol("Booleans");
    let counts = grammar.symbol("Counts");
    let mut rules: Vec<(String, _, Vec<_>)> = vec![("accept".to_string(), program, vec![booleans])];
    for symbol in alphabet {
        rules.push((format!("Q_{symbol}"), booleans, vec![]));
    }
    let operations = [
        ("not", booleans, vec![booleans]),
        ("and", booleans, vec![booleans, booleans]),
        ("<=", booleans, vec![counts, counts]),
        ("true", booleans, vec![]),
        ("#", counts, vec![booleans]),
        ("?", counts, vec![booleans, counts, counts]),
        ("+", counts, vec![counts, counts]),
        ("-", counts, vec![counts, counts]),
        ("min", counts, vec![counts, counts]),
        ("max", counts, vec![counts, counts]),
        ("1", counts, vec![]),
    ];
    for (name, lhs, rhs) in operations {
        rules.push((name.to_string(), lhs, rhs));
    }
    for (name, lhs, rhs) in rules {
        grammar
            .add_rule(&name, lhs, &rhs)
            .expect("the C-RASP rules have distinct names");
    }
    grammar
}

/// A rule of a grammar that is not a C-RASP rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownRuleError {
    name: String,
}

impl fmt::Display for UnknownRuleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a C-RASP rule", self.name)
    }
}

impl std::error::Error for UnknownRuleError {}

/// The meanings of C-RASP operations and programs, as their values at every prefix of all strings up to some length
/// (see [`PrefixTree`]).
///
/// This computes the same values as ULTK's `PackedCRASPRepresentation` (in
/// `src/examples/crasp/representations/packed.py`): bit-packed Booleans, and counts in the smallest integer type that
/// holds them.
#[derive(Clone, Debug)]
pub struct CraspSemantics {
    tree: PrefixTree,
    /// The operation of each rule, indexed by [`RuleId::index`].
    operations: Vec<Operation>,
}

impl CraspSemantics {
    /// Creates the semantics of a C-RASP grammar (see [`crasp_grammar`]) over the strings of a prefix tree, which must
    /// use the same alphabet.
    ///
    /// # Errors
    ///
    /// Returns an [`UnknownRuleError`] if a rule of the grammar is not a C-RASP rule over the tree's alphabet.
    pub fn new(grammar: &Grammar, tree: PrefixTree) -> Result<Self, UnknownRuleError> {
        let mut operations = Vec::with_capacity(grammar.rules().len());
        for rule in grammar.rules() {
            let operation = match rule.name() {
                "accept" => Operation::Accept,
                "not" => Operation::Not,
                "and" => Operation::And,
                "<=" => Operation::LessEqual,
                "true" => Operation::True,
                "#" => Operation::Count,
                "?" => Operation::Conditional,
                "+" => Operation::Add,
                "-" => Operation::Subtract,
                "min" => Operation::Minimum,
                "max" => Operation::Maximum,
                "1" => Operation::One,
                name => {
                    let symbol = name.strip_prefix("Q_").and_then(|symbol| {
                        let mut characters = symbol.chars();
                        let character = characters.next()?;
                        characters.next().is_none().then_some(character)
                    });
                    let position = symbol.and_then(|symbol| {
                        tree.alphabet().iter().position(|&letter| letter == symbol)
                    });
                    let Some(position) = position else {
                        return Err(UnknownRuleError {
                            name: name.to_string(),
                        });
                    };
                    Operation::SymbolIs(position)
                }
            };
            operations.push(operation);
        }
        Ok(CraspSemantics { tree, operations })
    }

    /// The strings whose prefixes values are computed at.
    #[must_use]
    pub fn tree(&self) -> &PrefixTree {
        &self.tree
    }

    /// The number of positions with a value: one per prefix, which (for a universe of all strings up to some length)
    /// is also one per string.
    fn len(&self) -> usize {
        self.tree.len()
    }

    /// At each prefix, the number of its positions at which `bits` is true: its own bit plus the count at its parent.
    fn count(&self, bits: &Bits, output: &mut Counts) {
        let max_length = self.tree.max_length();
        let mut counts: Vec<i64> = vec![0; self.len()];
        let alphabet_size = self.tree.alphabet().len();
        for position in self.tree.level(1) {
            counts[position] = i64::from(bits.get(position));
        }
        for length in 2..=max_length {
            let parents = self.tree.level(length - 1);
            let children = self.tree.level(length);
            for (offset, child) in children.enumerate() {
                let parent = parents.start + offset / alphabet_size;
                counts[child] = counts[parent] + i64::from(bits.get(child));
            }
        }
        let assigned = output.assign_values(counts.iter().copied());
        assigned.expect("counts are at most the length of a string");
    }
}

impl Semantics for CraspSemantics {
    type Value = CraspValue;

    fn evaluate_terminal(&self, rule: RuleId) -> Result<CraspValue, EvalError> {
        let len = self.len();
        let value = match self.operations[rule.index()] {
            Operation::SymbolIs(symbol) => CraspValue::Booleans(Bits::from_fn(len, |position| {
                self.tree.last_symbol_of(position) == symbol
            })),
            Operation::True => CraspValue::Booleans(Bits::from_fn(len, |_| true)),
            Operation::One => CraspValue::Counts(Counts::constant(len, 1)),
            operation => panic!("{operation:?} is not a terminal"),
        };
        Ok(value)
    }

    fn apply_rule(
        &self,
        rule: RuleId,
        children: &[&CraspValue],
        output: &mut CraspValue,
    ) -> Result<(), EvalError> {
        use CraspValue::{Acceptance, Booleans, Counts as CountsValue};

        let operation = self.operations[rule.index()];
        match (operation, children) {
            (Operation::Accept, [Booleans(bits)]) => {
                // every string is a prefix, so a program accepts a string iff its operation is true there
                *bits_output(output, Acceptance) = bits.clone();
            }
            (Operation::Not, [Booleans(bits)]) => {
                bits_output(output, Booleans).assign_not(bits, self.len());
            }
            (Operation::And, [Booleans(left), Booleans(right)]) => {
                bits_output(output, Booleans).assign_and(left, right);
            }
            (Operation::LessEqual, [CountsValue(left), CountsValue(right)]) => {
                Counts::less_equal(left, right, bits_output(output, Booleans));
            }
            (Operation::Count, [Booleans(bits)]) => {
                self.count(bits, counts_output(output));
            }
            (
                Operation::Conditional,
                [
                    Booleans(condition),
                    CountsValue(if_true),
                    CountsValue(if_false),
                ],
            ) => {
                counts_output(output).assign_where(condition, if_true, if_false);
            }
            (Operation::Add, [CountsValue(left), CountsValue(right)]) => {
                counts_output(output).assign_binary(left, right, |left, right| left + right)?;
            }
            (Operation::Subtract, [CountsValue(left), CountsValue(right)]) => {
                counts_output(output).assign_binary(left, right, |left, right| left - right)?;
            }
            (Operation::Minimum, [CountsValue(left), CountsValue(right)]) => {
                counts_output(output).assign_extremum(left, right, Extremum::Minimum);
            }
            (Operation::Maximum, [CountsValue(left), CountsValue(right)]) => {
                counts_output(output).assign_extremum(left, right, Extremum::Maximum);
            }
            (operation, children) => {
                panic!(
                    "{operation:?} cannot be applied to {} children of these types",
                    children.len()
                )
            }
        }
        Ok(())
    }
}

/// The bits of `output` as the given variant (`Booleans` or `Acceptance`), reusing its memory if it already holds
/// bits.
fn bits_output(output: &mut CraspValue, variant: fn(Bits) -> CraspValue) -> &mut Bits {
    let bits = match mem::take(output) {
        CraspValue::Booleans(bits) | CraspValue::Acceptance(bits) => bits,
        CraspValue::Empty | CraspValue::Counts(_) => Bits::default(),
    };
    *output = variant(bits);
    match output {
        CraspValue::Booleans(bits) | CraspValue::Acceptance(bits) => bits,
        CraspValue::Empty | CraspValue::Counts(_) => unreachable!("just set to bits"),
    }
}

/// The integers of `output`, reusing its memory if it already holds integers.
fn counts_output(output: &mut CraspValue) -> &mut Counts {
    if !matches!(output, CraspValue::Counts(_)) {
        *output = CraspValue::Counts(Counts::default());
    }
    let CraspValue::Counts(counts) = output else {
        unreachable!("just set to counts");
    };
    counts
}
