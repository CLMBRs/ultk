//! A ready-made [`Semantics`] given by one closure per rule.

use std::hash::Hash;

use crate::grammar::{Grammar, RuleId};
use crate::semantics::{EvalError, Semantics};

/// The meaning of a terminal rule.
pub(crate) type TerminalFunction<V> = Box<dyn Fn() -> Result<V, EvalError> + Send + Sync>;

/// The meaning of a non-terminal rule, from the meanings of its children.
pub(crate) type RuleFunction<V> = Box<dyn Fn(&[&V]) -> Result<V, EvalError> + Send + Sync>;

/// A [`Semantics`] given by one closure per rule: the easiest way to define what the expressions of a grammar mean.
/// The [`rule!`](crate::rule) macro writes a rule's closure with one argument per child, and
/// [`ClosureGrammar`](crate::ClosureGrammar) builds a grammar and its `ClosureSemantics` together.
///
/// Closures must be `Send + Sync` (true of closures that only capture such values, e.g. numbers), so that
/// [`run_parallel`](crate::AdditiveCostEnumerator::run_parallel) can call them from several threads.
///
/// Each closure computes a new value, so this is somewhat slower than implementing [`Semantics`] directly, which can
/// reuse memory and share work between rules (see the `ultk-crasp` crate for an example).
///
/// # Examples
///
/// ```
/// use ultk_enumeration::{ClosureSemantics, Grammar, rule};
///
/// let mut grammar = Grammar::new("bool");
/// let boolean = grammar.start();
/// let and = grammar.add_rule("and", boolean, &[boolean, boolean]).expect("a new rule");
/// let yes = grammar.add_rule("true", boolean, &[]).expect("a new rule");
///
/// let mut semantics: ClosureSemantics<bool> = ClosureSemantics::new(&grammar);
/// semantics.set_terminal(yes, || true);
/// semantics.set_rule(and, rule!(|p, q| *p && *q));
/// ```
pub struct ClosureSemantics<V> {
    terminals: Vec<Option<TerminalFunction<V>>>,
    rules: Vec<Option<RuleFunction<V>>>,
}

impl<V> ClosureSemantics<V> {
    /// Creates a semantics for a grammar, with no closures yet: set one for each rule with [`set_terminal`] or
    /// [`set_rule`] (or their fallible versions) before enumerating.
    ///
    /// [`set_terminal`]: ClosureSemantics::set_terminal
    /// [`set_rule`]: ClosureSemantics::set_rule
    #[must_use]
    pub fn new(grammar: &Grammar) -> Self {
        let num_rules = grammar.rules().len();
        ClosureSemantics {
            terminals: (0..num_rules).map(|_| None).collect(),
            rules: (0..num_rules).map(|_| None).collect(),
        }
    }

    /// Sets the meaning of a terminal rule.
    pub fn set_terminal(&mut self, rule: RuleId, function: impl Fn() -> V + Send + Sync + 'static) {
        self.try_set_terminal(rule, move || Ok(function()));
    }

    /// Sets the meaning of a terminal rule, which may be undefined.
    pub fn try_set_terminal(
        &mut self,
        rule: RuleId,
        function: impl Fn() -> Result<V, EvalError> + Send + Sync + 'static,
    ) {
        self.terminals[rule.index()] = Some(Box::new(function));
    }

    /// Sets the meaning of a non-terminal rule, from the meanings of its children.
    pub fn set_rule(
        &mut self,
        rule: RuleId,
        function: impl Fn(&[&V]) -> V + Send + Sync + 'static,
    ) {
        self.try_set_rule(rule, move |children: &[&V]| Ok(function(children)));
    }

    /// Sets the meaning of a non-terminal rule, which may be undefined.
    pub fn try_set_rule(
        &mut self,
        rule: RuleId,
        function: impl Fn(&[&V]) -> Result<V, EvalError> + Send + Sync + 'static,
    ) {
        self.rules[rule.index()] = Some(Box::new(function));
    }
}

impl<V> ClosureSemantics<V> {
    /// Sets the meaning of a terminal rule to a closure that is already boxed.
    pub(crate) fn set_boxed_terminal(&mut self, rule: RuleId, function: TerminalFunction<V>) {
        self.terminals[rule.index()] = Some(function);
    }

    /// Sets the meaning of a non-terminal rule to a closure that is already boxed.
    pub(crate) fn set_boxed_rule(&mut self, rule: RuleId, function: RuleFunction<V>) {
        self.rules[rule.index()] = Some(function);
    }
}

impl<V: Clone + Default + Eq + Hash> Semantics for ClosureSemantics<V> {
    type Value = V;

    /// # Panics
    ///
    /// Panics if no closure was set for the rule.
    fn evaluate_terminal(&self, rule: RuleId) -> Result<V, EvalError> {
        let function = self.terminals[rule.index()]
            .as_ref()
            .expect("set a closure for every terminal rule with `set_terminal`");
        function()
    }

    /// # Panics
    ///
    /// Panics if no closure was set for the rule.
    fn apply_rule(&self, rule: RuleId, children: &[&V], output: &mut V) -> Result<(), EvalError> {
        let function = self.rules[rule.index()]
            .as_ref()
            .expect("set a closure for every non-terminal rule with `set_rule`");
        *output = function(children)?;
        Ok(())
    }
}
