//! Building a grammar and its [`ClosureSemantics`] together, one rule at a time.

use crate::closure_semantics::{ClosureSemantics, RuleFunction, TerminalFunction};
use crate::grammar::{Grammar, GrammarError, RuleId, SymbolId};
use crate::semantics::EvalError;

/// What a rule means: a closure computing its meaning.
enum Meaning<V> {
    Terminal(TerminalFunction<V>),
    NonTerminal(RuleFunction<V>),
}

/// A rule together with its meaning: its name, the symbols of its children and of its result, and a closure.
///
/// The [`rule!`](crate::rule) macro is the easiest way to write one, e.g.
/// `rule!("and": bool, bool -> bool, |p, q| p & q)`.
pub struct RuleDefinition<V> {
    name: String,
    lhs: String,
    rhs: Vec<String>,
    meaning: Meaning<V>,
}

impl<V> RuleDefinition<V> {
    /// A terminal rule `name: -> lhs`, whose meaning is `function()`.
    pub fn terminal(
        name: impl Into<String>,
        lhs: &str,
        function: impl Fn() -> V + Send + Sync + 'static,
    ) -> Self {
        Self::try_terminal(name, lhs, move || Ok(function()))
    }

    /// A terminal rule whose meaning may be undefined.
    pub fn try_terminal(
        name: impl Into<String>,
        lhs: &str,
        function: impl Fn() -> Result<V, EvalError> + Send + Sync + 'static,
    ) -> Self {
        RuleDefinition {
            name: name.into(),
            lhs: lhs.to_string(),
            rhs: Vec::new(),
            meaning: Meaning::Terminal(Box::new(function)),
        }
    }

    /// A rule `name: rhs -> lhs`, whose meaning is `function` of the meanings of its children (see
    /// [`rule!`](crate::rule) for writing `function` with one argument per child).
    ///
    /// # Panics
    ///
    /// Panics if `rhs` is empty: a rule without children is a terminal.
    pub fn non_terminal(
        name: impl Into<String>,
        lhs: &str,
        rhs: &[&str],
        function: impl Fn(&[&V]) -> V + Send + Sync + 'static,
    ) -> Self {
        Self::try_non_terminal(name, lhs, rhs, move |children: &[&V]| {
            Ok(function(children))
        })
    }

    /// A non-terminal rule whose meaning may be undefined.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` is empty: a rule without children is a terminal.
    pub fn try_non_terminal(
        name: impl Into<String>,
        lhs: &str,
        rhs: &[&str],
        function: impl Fn(&[&V]) -> Result<V, EvalError> + Send + Sync + 'static,
    ) -> Self {
        assert!(
            !rhs.is_empty(),
            "a rule without children is a terminal: use `RuleDefinition::terminal`"
        );
        RuleDefinition {
            name: name.into(),
            lhs: lhs.to_string(),
            rhs: rhs.iter().map(|symbol| symbol.to_string()).collect(),
            meaning: Meaning::NonTerminal(Box::new(function)),
        }
    }

    /// The name of the rule.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Builds a [`Grammar`] and its [`ClosureSemantics`] together: each rule is added with its meaning, and symbols are
/// named by strings and created as they first appear.  This is the counterpart of `Grammar.from_module` in ULTK's
/// Python package, which builds rules from functions.
///
/// # Examples
///
/// All at once, from a list of rules (written with [`rule!`](crate::rule)):
///
/// ```
/// use ultk_enumeration::{AdditiveCostEnumerator, ClosureGrammar, EnumeratorOptions, rule};
///
/// // meanings are truth tables: one bit for each of the 4 assignments to (p, q)
/// let (grammar, semantics) = ClosureGrammar::from_rules(
///     "bool",
///     [
///         rule!("and": bool, bool -> bool, |p, q| p & q),
///         rule!("not": bool -> bool, |p| !p & 0b1111),
///         rule!("p": -> bool, || 0b1100_u8),
///         rule!("q": -> bool, || 0b1010_u8),
///     ],
/// )
/// .expect("distinct rule names");
/// let mut enumerator = AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
///     .expect("valid options");
/// enumerator.run(ultk_enumeration::UNBOUNDED).expect("no evaluation errors");
/// assert_eq!(enumerator.num_meanings(enumerator.grammar().start()), 16);
/// ```
///
/// Or one rule at a time, e.g. in a loop:
///
/// ```
/// use ultk_enumeration::{ClosureGrammar, rule};
///
/// let mut rules: ClosureGrammar<u8> = ClosureGrammar::new("bool");
/// rules.add(rule!("and": bool, bool -> bool, |p, q| p & q)).expect("a new rule");
/// for variable in 0..3 {
///     rules.add(rule!((format!("x{variable}")): -> bool, || 1 << variable)).expect("a new rule");
/// }
/// let (grammar, semantics) = rules.build();
/// assert_eq!(grammar.rules().len(), 4);
/// ```
pub struct ClosureGrammar<V> {
    grammar: Grammar,
    meanings: Vec<Meaning<V>>,
}

impl<V> ClosureGrammar<V> {
    /// Starts a grammar with no rules, whose only symbol is its start symbol.
    #[must_use]
    pub fn new(start: &str) -> Self {
        ClosureGrammar {
            grammar: Grammar::new(start),
            meanings: Vec::new(),
        }
    }

    /// Builds a grammar and its semantics from rules, added in order.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError::DuplicateRule`] if two rules have the same name.
    pub fn from_rules(
        start: &str,
        rules: impl IntoIterator<Item = RuleDefinition<V>>,
    ) -> Result<(Grammar, ClosureSemantics<V>), GrammarError> {
        let mut builder = ClosureGrammar::new(start);
        for rule in rules {
            builder.add(rule)?;
        }
        Ok(builder.build())
    }

    /// Adds a rule and its meaning, after the rules already added, creating its symbols if they are new.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError::DuplicateRule`] if the grammar already has a rule with this name.
    pub fn add(&mut self, definition: RuleDefinition<V>) -> Result<RuleId, GrammarError> {
        let lhs = self.grammar.symbol(&definition.lhs);
        let rhs: Vec<SymbolId> = definition
            .rhs
            .iter()
            .map(|symbol| self.grammar.symbol(symbol))
            .collect();
        let rule = self.grammar.add_rule(&definition.name, lhs, &rhs)?;
        self.meanings.push(definition.meaning);
        Ok(rule)
    }

    /// The grammar so far.
    #[must_use]
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// Finishes building, returning the grammar and its semantics.
    #[must_use]
    pub fn build(self) -> (Grammar, ClosureSemantics<V>) {
        let mut semantics = ClosureSemantics::new(&self.grammar);
        for (rule, meaning) in self.grammar.rule_ids().zip(self.meanings) {
            match meaning {
                Meaning::Terminal(function) => semantics.set_boxed_terminal(rule, function),
                Meaning::NonTerminal(function) => semantics.set_boxed_rule(rule, function),
            }
        }
        (self.grammar, semantics)
    }
}
