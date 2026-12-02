//! Grammars: symbols (the types of expressions) and the rules that build expressions of each symbol.

use std::fmt;

/// A symbol of a grammar (a non-terminal, i.e. a type of expressions), identified by its position in the grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymbolId(u32);

impl SymbolId {
    /// The position of this symbol in its grammar (see [`Grammar::symbols`]).
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A rule of a grammar, identified by its position in the grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuleId(u32);

impl RuleId {
    /// The position of this rule in its grammar (see [`Grammar::rules`]).
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A rule `name: rhs[0], ..., rhs[n - 1] -> lhs`, which builds an expression of symbol `lhs` from expressions (its
/// children) of the symbols in `rhs`.  A rule with no children is a terminal.
///
/// A rule only describes the syntax of expressions: what an expression means is given separately, by a
/// [`Semantics`](crate::Semantics).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    name: String,
    lhs: SymbolId,
    rhs: Vec<SymbolId>,
}

impl Rule {
    /// The name of the rule, which identifies it in its grammar, and is how expressions are written.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The symbol of the expressions that the rule builds.
    #[must_use]
    pub fn lhs(&self) -> SymbolId {
        self.lhs
    }

    /// The symbols of the rule's children, in order.
    #[must_use]
    pub fn rhs(&self) -> &[SymbolId] {
        &self.rhs
    }

    /// Whether the rule is a terminal, i.e. has no children.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        self.rhs.is_empty()
    }
}

/// An error in building a grammar.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GrammarError {
    /// A rule with this name is already in the grammar.
    DuplicateRule(String),
}

impl fmt::Display for GrammarError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarError::DuplicateRule(name) => {
                write!(formatter, "the grammar already has a rule named {name:?}")
            }
        }
    }
}

impl std::error::Error for GrammarError {}

/// A context-free grammar: symbols, a start symbol, and rules.
///
/// Symbols and rules are identified by their positions ([`SymbolId`] and [`RuleId`]), in the order in which they were
/// added.  This order matters for enumeration: among expressions of equal cost, the enumerators prefer earlier rules
/// (see [`AdditiveCostEnumerator`](crate::AdditiveCostEnumerator)).
///
/// # Examples
///
/// ```
/// use ultk_enumeration::Grammar;
///
/// let mut grammar = Grammar::new("bool");
/// let boolean = grammar.start();
/// grammar.add_rule("and", boolean, &[boolean, boolean]).expect("a new rule");
/// grammar.add_rule("p", boolean, &[]).expect("a new rule");
/// assert_eq!(grammar.rules().len(), 2);
/// ```
#[derive(Clone, Debug)]
pub struct Grammar {
    symbols: Vec<String>,
    rules: Vec<Rule>,
    start: SymbolId,
}

impl Grammar {
    /// Creates a grammar with no rules, whose only symbol is its start symbol.
    #[must_use]
    pub fn new(start: &str) -> Self {
        Grammar {
            symbols: vec![start.to_string()],
            rules: Vec::new(),
            start: SymbolId(0),
        }
    }

    /// The start symbol, whose expressions are the grammar's whole expressions (e.g. programs).
    #[must_use]
    pub fn start(&self) -> SymbolId {
        self.start
    }

    /// Gets the symbol with a name, adding it to the grammar if it is new.
    pub fn symbol(&mut self, name: &str) -> SymbolId {
        if let Some(symbol) = self.find_symbol(name) {
            return symbol;
        }
        self.symbols.push(name.to_string());
        SymbolId(to_u32(self.symbols.len() - 1))
    }

    /// Finds the symbol with a name, if the grammar has one.
    #[must_use]
    pub fn find_symbol(&self, name: &str) -> Option<SymbolId> {
        let position = self.symbols.iter().position(|symbol| symbol == name)?;
        Some(SymbolId(to_u32(position)))
    }

    /// The names of the symbols, indexed by [`SymbolId::index`].
    #[must_use]
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    /// The name of a symbol.
    ///
    /// # Panics
    ///
    /// Panics if the symbol is not from this grammar.
    #[must_use]
    pub fn symbol_name(&self, symbol: SymbolId) -> &str {
        &self.symbols[symbol.index()]
    }

    /// Adds a rule `name: rhs -> lhs`, after the rules already in the grammar.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError::DuplicateRule`] if the grammar already has a rule with this name.
    ///
    /// # Panics
    ///
    /// Panics if `lhs` or a symbol of `rhs` is not from this grammar.
    pub fn add_rule(
        &mut self,
        name: &str,
        lhs: SymbolId,
        rhs: &[SymbolId],
    ) -> Result<RuleId, GrammarError> {
        let all_symbols = std::iter::once(&lhs).chain(rhs);
        for symbol in all_symbols {
            assert!(
                symbol.index() < self.symbols.len(),
                "{symbol:?} is not a symbol of this grammar"
            );
        }
        if self.find_rule(name).is_some() {
            return Err(GrammarError::DuplicateRule(name.to_string()));
        }
        self.rules.push(Rule {
            name: name.to_string(),
            lhs,
            rhs: rhs.to_vec(),
        });
        Ok(RuleId(to_u32(self.rules.len() - 1)))
    }

    /// The rules, indexed by [`RuleId::index`], in the order in which they were added.
    #[must_use]
    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// The identifiers of the rules, in the order in which they were added.
    pub fn rule_ids(&self) -> impl Iterator<Item = RuleId> + use<> {
        (0..to_u32(self.rules.len())).map(RuleId)
    }

    /// A rule of the grammar.
    ///
    /// # Panics
    ///
    /// Panics if the rule is not from this grammar.
    #[must_use]
    pub fn rule(&self, rule: RuleId) -> &Rule {
        &self.rules[rule.index()]
    }

    /// Finds the rule with a name, if the grammar has one.
    #[must_use]
    pub fn find_rule(&self, name: &str) -> Option<RuleId> {
        let position = self.rules.iter().position(|rule| rule.name == name)?;
        Some(RuleId(to_u32(position)))
    }
}

/// Converts a count of symbols or rules to `u32`, which identifiers use to save memory.
fn to_u32(count: usize) -> u32 {
    u32::try_from(count).expect("a grammar has fewer than 2^32 symbols and rules")
}
