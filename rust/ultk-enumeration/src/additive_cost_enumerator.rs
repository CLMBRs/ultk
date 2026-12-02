//! Enumeration of minimal expressions for costs that are sums of positive rule costs.

use std::cmp::Reverse;
use std::fmt;
use std::mem;
use std::ops::Range;

use ahash::RandomState;
use indexmap::IndexSet;

use crate::grammar::{Grammar, RuleId, SymbolId};
use crate::semantics::{EvalError, Semantics};

/// A cost.  Rule costs are positive integers; the cost of an expression is the sum of the costs of its rules.
///
/// Costs that are not integers can be scaled to integers (e.g. by a common denominator) without changing which
/// expressions are minimal.
pub type Cost = u64;

/// A cost bound with no limit: `run(UNBOUNDED)` enumerates until the grammar is saturated (which, for grammars with
/// infinitely many meanings, never happens).
pub const UNBOUNDED: Cost = Cost::MAX;

/// A meaning found by an enumerator, identified by its position among the meanings of its symbol, which is the order
/// in which they were found (so in order of cost).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeaningId(u32);

impl MeaningId {
    /// The position of this meaning among the meanings of its symbol.
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Which meanings an enumerator finds (see [`AdditiveCostEnumerator`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    /// Every meaning of the grammar's start symbol, and the meanings of other symbols it may need.
    #[default]
    StartSymbol,
    /// Every meaning of this symbol, and the meanings of other symbols it may need.
    Symbol(SymbolId),
    /// Every meaning of every symbol.
    AllSymbols,
}

/// What an enumerator does when the meaning of a candidate expression cannot be computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ErrorHandling {
    /// Stop, and return the error.
    #[default]
    Fail,
    /// Skip the candidate.
    Skip,
}

/// Options for creating an [`AdditiveCostEnumerator`].
#[derive(Clone, Debug, Default)]
pub struct EnumeratorOptions {
    /// The cost of each rule, indexed by [`RuleId::index`]; each must be positive.  By default, every rule costs 1, so
    /// that the cost of an expression is its number of nodes.
    pub rule_costs: Option<Vec<Cost>>,
    /// Which meanings to find.
    pub target: Target,
    /// What to do when a meaning cannot be computed.
    pub errors: ErrorHandling,
}

/// An error in creating or running an enumerator.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnumeratorError {
    /// The rule costs are not one positive cost per rule.
    InvalidRuleCosts(String),
    /// The meaning of a candidate expression with this rule at the top could not be computed.
    Evaluation {
        /// The rule at the top of the candidate.
        rule: RuleId,
        /// Why its meaning could not be computed.
        error: EvalError,
    },
}

impl fmt::Display for EnumeratorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EnumeratorError::InvalidRuleCosts(reason) => {
                write!(formatter, "invalid rule costs: {reason}")
            }
            EnumeratorError::Evaluation { rule, error } => {
                write!(formatter, "evaluating {rule:?}: {error}")
            }
        }
    }
}

impl std::error::Error for EnumeratorError {}

/// The minimal expression found for a meaning: its cost, its top-most rule, and the meanings of its children (one
/// per symbol of the rule's right-hand side).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State<'enumerator> {
    /// The minimal cost of an expression with this meaning.
    pub cost: Cost,
    /// The top-most rule of a minimal expression.
    pub rule: RuleId,
    /// The meanings of the children of a minimal expression, as meanings of the symbols of the rule's right-hand side.
    pub children: &'enumerator [MeaningId],
}

/// A rule that can be part of an expression of the target, and the context cost of its left-hand side.
#[derive(Clone, Copy, Debug)]
struct OrderedRule {
    rule: RuleId,
    context_cost: Cost,
}

/// How a meaning was found, stored compactly: its children are in the enumerator's shared `children` list.
#[derive(Clone, Copy, Debug)]
struct StoredState {
    cost: Cost,
    rule: RuleId,
    children_start: usize,
}

/// The meanings of one symbol, in the order in which they were found.
struct SymbolMeanings<V> {
    /// The meanings, which also gives each meaning its position.
    values: IndexSet<V, RandomState>,
    /// How each meaning was found, parallel to `values`.
    states: Vec<StoredState>,
    /// The costs at which this symbol has meanings, in increasing order.
    level_costs: Vec<Cost>,
    /// For each cost in `level_costs`, the position of its first meaning: meanings are found in order of cost, so the
    /// meanings of each cost are contiguous.
    level_starts: Vec<usize>,
}

impl<V> SymbolMeanings<V> {
    fn new() -> Self {
        SymbolMeanings {
            values: IndexSet::with_hasher(RandomState::new()),
            states: Vec::new(),
            level_costs: Vec::new(),
            level_starts: Vec::new(),
        }
    }

    /// The positions of the meanings with minimal cost `cost` (empty if there are none).
    fn level(&self, cost: Cost) -> Range<usize> {
        let Ok(level) = self.level_costs.binary_search(&cost) else {
            return 0..0;
        };
        let end = match self.level_starts.get(level + 1) {
            Some(&next_start) => next_start,
            None => self.values.len(),
        };
        self.level_starts[level]..end
    }
}

/// Enumerates the meanings expressible by a [`Grammar`], together with a minimal-cost expression for each, where the
/// cost of an expression is the sum of the positive costs of its rules.
///
/// This is a port of ULTK's Python `AdditiveCostEnumerator` (in `ultk.language.grammar.enumeration`), which documents
/// the algorithm in detail, and finds exactly the same meanings, costs and minimal expressions, including how ties are
/// broken.  In short:
///
/// - Meanings are compositional (see [`Semantics`]), so it suffices to keep one minimal expression per meaning of each
///   symbol, and to build larger expressions only from those.
/// - Meanings are found one cost level at a time: at level `c`, every meaning with a smaller minimal cost is known,
///   so a meaning first found at level `c` has minimal cost `c`.  Only levels that can occur are processed.
/// - With a target (by default, the start symbol), a meaning of another symbol `X` is only needed if its cost plus the
///   context cost of `X` (see [`context_cost`](Self::context_cost)) is at most the cost bound.  Levels are then
///   processed in order of cost plus context cost, as in A* search.
/// - Among expressions of equal cost, earlier rules (grouped by left-hand side, in the order in which the left-hand
///   sides first appear in the grammar), and then earlier children, are preferred.
///
/// `run` can be called again with a larger bound to continue an enumeration.
pub struct AdditiveCostEnumerator<S: Semantics> {
    grammar: Grammar,
    semantics: S,
    errors: ErrorHandling,
    rule_costs: Vec<Cost>,
    target: Option<SymbolId>,
    /// The context cost of each symbol, or `None` if it cannot be part of an expression of the target.
    context_costs: Vec<Option<Cost>>,
    /// The rules to process, in the order in which they are processed at each priority.
    ordered_rules: Vec<OrderedRule>,
    meanings: Vec<SymbolMeanings<S::Value>>,
    /// The children of every stored state, which refer to them by position.
    children: Vec<MeaningId>,
    /// Every (symbol, cost) pair with cost + context cost at most this has been completely processed.
    processed_priority: Cost,
    /// All meanings of the target (or, with no target, of every symbol) with minimal cost at most this are known.
    completed_cost: Cost,
    /// The number of candidate expressions whose meanings have been computed.
    num_candidates: u64,
}

impl<S: Semantics> AdditiveCostEnumerator<S> {
    /// Creates an enumerator, which owns the grammar and its semantics.
    ///
    /// # Errors
    ///
    /// Returns [`EnumeratorError::InvalidRuleCosts`] if the options give rule costs that are not one positive cost
    /// per rule.
    pub fn new(
        grammar: Grammar,
        semantics: S,
        options: EnumeratorOptions,
    ) -> Result<Self, EnumeratorError> {
        let num_rules = grammar.rules().len();
        let rule_costs = options.rule_costs.unwrap_or_else(|| vec![1; num_rules]);
        if rule_costs.len() != num_rules {
            return Err(EnumeratorError::InvalidRuleCosts(format!(
                "{} costs for {num_rules} rules",
                rule_costs.len()
            )));
        }
        if let Some(position) = rule_costs.iter().position(|&cost| cost == 0) {
            let name = grammar.rules()[position].name();
            return Err(EnumeratorError::InvalidRuleCosts(format!(
                "rule {name:?} costs 0, but rule costs must be positive"
            )));
        }
        let target = match options.target {
            Target::StartSymbol => Some(grammar.start()),
            Target::Symbol(symbol) => Some(symbol),
            Target::AllSymbols => None,
        };
        let context_costs = match target {
            Some(target) => compute_context_costs(&grammar, &rule_costs, target),
            None => vec![Some(0); grammar.symbols().len()],
        };
        let ordered_rules = order_rules(&grammar, &context_costs);
        let meanings = (0..grammar.symbols().len())
            .map(|_| SymbolMeanings::new())
            .collect();
        Ok(AdditiveCostEnumerator {
            grammar,
            semantics,
            errors: options.errors,
            rule_costs,
            target,
            context_costs,
            ordered_rules,
            meanings,
            children: Vec::new(),
            processed_priority: 0,
            completed_cost: 0,
            num_candidates: 0,
        })
    }

    /// The grammar whose expressions are enumerated.
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// The semantics of the grammar.
    pub fn semantics(&self) -> &S {
        &self.semantics
    }

    /// The symbol whose meanings are wanted, or `None` if every meaning of every symbol is.
    pub fn target(&self) -> Option<SymbolId> {
        self.target
    }

    /// Finds every meaning of the target with minimal cost up to `max_cost` (or, with no target, every meaning of
    /// every symbol), together with a minimal expression for each.
    ///
    /// Each iteration processes one level: the smallest priority (cost plus context cost) above the last one processed
    /// at which some rule can combine known meanings.  Enumeration stops when the next level is above `max_cost`, or
    /// when the grammar is saturated.  Calling `run` again with a larger bound continues the enumeration.
    ///
    /// # Errors
    ///
    /// Returns [`EnumeratorError::Evaluation`] if the meaning of a candidate cannot be computed and the enumerator was
    /// created with [`ErrorHandling::Fail`].  The meanings found so far are kept, but the level being processed is
    /// incomplete.
    pub fn run(&mut self, max_cost: Cost) -> Result<(), EnumeratorError> {
        self.run_with(max_cost, Self::expand_rule)
    }

    /// The loop of [`run`](Self::run), expanding each rule at each level with `expand_rule` (which is
    /// [`expand_rule`](Self::expand_rule), or its parallel version).
    fn run_with(
        &mut self,
        max_cost: Cost,
        mut expand_rule: impl FnMut(&mut Self, RuleId, Cost) -> Result<(), EnumeratorError>,
    ) -> Result<(), EnumeratorError> {
        loop {
            let Some(priority) = self.next_priority() else {
                // saturated: no rule can make anything new
                self.completed_cost = UNBOUNDED;
                return Ok(());
            };
            if priority > max_cost {
                // no meaning has a priority strictly between the last one processed and this one
                self.completed_cost = self.completed_cost.max(max_cost);
                return Ok(());
            }
            for position in 0..self.ordered_rules.len() {
                let OrderedRule { rule, context_cost } = self.ordered_rules[position];
                if let Some(cost) = priority.checked_sub(context_cost) {
                    expand_rule(self, rule, cost)?;
                }
            }
            self.processed_priority = priority;
            self.completed_cost = priority;
        }
    }

    /// Whether every expressible meaning (of the target, or with no target, of every symbol) has been found, i.e. no
    /// rule can combine known meanings into an expression above the last level processed.
    pub fn is_saturated(&self) -> bool {
        self.next_priority().is_none()
    }

    /// All meanings of the target (or, with no target, of every symbol) with minimal cost at most this are known.
    /// It is [`UNBOUNDED`] once the grammar is saturated.
    pub fn completed_cost(&self) -> Cost {
        self.completed_cost
    }

    /// All meanings of `symbol` with minimal cost at most this are known: the completed cost minus the symbol's
    /// context cost.  `None` if the symbol cannot be part of an expression of the target (so none of its meanings are
    /// found).
    pub fn completed_cost_of(&self, symbol: SymbolId) -> Option<Cost> {
        let context_cost = self.context_costs[symbol.index()]?;
        if self.completed_cost == UNBOUNDED {
            return Some(UNBOUNDED);
        }
        Some(self.completed_cost.saturating_sub(context_cost))
    }

    /// The context cost of a symbol: the smallest cost of the rest of an expression of the target that contains an
    /// expression of `symbol`, regardless of meaning.  Every expression of the target that contains an expression of
    /// `symbol` costing `c` costs at least `c` plus this.  It is 0 for the target itself (and, with no target, for
    /// every symbol), and `None` if the symbol cannot be part of an expression of the target.
    pub fn context_cost(&self, symbol: SymbolId) -> Option<Cost> {
        self.context_costs[symbol.index()]
    }

    /// The number of candidate expressions whose meanings have been computed so far.
    pub fn num_candidates(&self) -> u64 {
        self.num_candidates
    }

    /// The number of meanings of a symbol found so far.
    pub fn num_meanings(&self, symbol: SymbolId) -> usize {
        self.meanings[symbol.index()].values.len()
    }

    /// The meanings of a symbol found so far, in the order in which they were found (so in order of cost).
    pub fn meanings(&self, symbol: SymbolId) -> impl Iterator<Item = (MeaningId, &S::Value)> {
        let values = self.meanings[symbol.index()].values.iter();
        values
            .enumerate()
            .map(|(position, value)| (meaning_id(position), value))
    }

    /// A meaning of a symbol.
    ///
    /// # Panics
    ///
    /// Panics if the meaning has not been found.
    pub fn meaning(&self, symbol: SymbolId, meaning: MeaningId) -> &S::Value {
        self.meanings[symbol.index()]
            .values
            .get_index(meaning.index())
            .expect("a meaning that has been found")
    }

    /// The minimal expression found for a meaning of a symbol.
    ///
    /// # Panics
    ///
    /// Panics if the meaning has not been found.
    pub fn state(&self, symbol: SymbolId, meaning: MeaningId) -> State<'_> {
        let stored = self.meanings[symbol.index()].states[meaning.index()];
        let arity = self.grammar.rule(stored.rule).rhs().len();
        State {
            cost: stored.cost,
            rule: stored.rule,
            children: &self.children[stored.children_start..stored.children_start + arity],
        }
    }

    /// Writes the minimal expression found for a meaning of a symbol, as `rule(child, ..., child)` (or `rule` for a
    /// terminal).
    ///
    /// # Panics
    ///
    /// Panics if the meaning has not been found.
    pub fn write_expression(&self, symbol: SymbolId, meaning: MeaningId, output: &mut String) {
        let state = self.state(symbol, meaning);
        let rule = self.grammar.rule(state.rule);
        output.push_str(rule.name());
        if rule.is_terminal() {
            return;
        }
        output.push('(');
        let children = rule.rhs().iter().zip(state.children);
        for (position, (&child_symbol, &child)) in children.enumerate() {
            if position > 0 {
                output.push_str(", ");
            }
            self.write_expression(child_symbol, child, output);
        }
        output.push(')');
    }

    /// The minimal expression found for a meaning of a symbol (see
    /// [`write_expression`](Self::write_expression)).
    pub fn expression(&self, symbol: SymbolId, meaning: MeaningId) -> String {
        let mut output = String::new();
        self.write_expression(symbol, meaning, &mut output);
        output
    }

    /// The next level to process: the smallest priority (cost plus context cost) above the last one processed of an
    /// expression made of a rule and known meanings, or `None` if there is none (so the grammar is saturated).
    ///
    /// No meaning can have a priority strictly between the last one processed and this one: its minimal expression
    /// would consist of a rule and children with known meanings, so its priority would be one of those considered
    /// here.
    fn next_priority(&self) -> Option<Cost> {
        let mut best: Option<Cost> = None;
        for &OrderedRule { rule, context_cost } in &self.ordered_rules {
            let rule_cost = self.rule_costs[rule.index()];
            // This rule has been processed up to this cost.  (It can be negative in principle; since every cost is
            // positive, clamping it to 0 gives the same results.)
            let processed = self.processed_priority.saturating_sub(context_cost);
            let child_symbols = self.grammar.rule(rule).rhs();
            let total = if child_symbols.is_empty() {
                (rule_cost > processed).then_some(rule_cost)
            } else {
                let child_costs: Vec<&[Cost]> = child_symbols
                    .iter()
                    .map(|symbol| self.meanings[symbol.index()].level_costs.as_slice())
                    .collect();
                min_sum_above(&child_costs, processed.saturating_sub(rule_cost))
                    .map(|children_cost| rule_cost + children_cost)
            };
            if let Some(total) = total {
                let priority = total.saturating_add(context_cost);
                if best.is_none_or(|best| priority < best) {
                    best = Some(priority);
                }
            }
        }
        best
    }

    /// Adds all new meanings of the rule's left-hand side whose minimal expressions have `rule` at the top and cost
    /// `cost`.
    fn expand_rule(&mut self, rule: RuleId, cost: Cost) -> Result<(), EnumeratorError> {
        let Some(budget) = cost.checked_sub(self.rule_costs[rule.index()]) else {
            return Ok(());
        };
        let lhs = self.grammar.rule(rule).lhs();
        let child_symbols: Vec<SymbolId> = self.grammar.rule(rule).rhs().to_vec();
        if child_symbols.is_empty() {
            if budget == 0 {
                self.num_candidates += 1;
                match self.semantics.evaluate_terminal(rule) {
                    Ok(value) => {
                        if !self.meanings[lhs.index()].values.contains(&value) {
                            self.add(lhs, value, cost, rule, &[]);
                        }
                    }
                    Err(error) => self.handle(rule, error)?,
                }
            }
            return Ok(());
        }

        let mut splits: Vec<Vec<Cost>> = Vec::new();
        split_cost(
            &self.meanings,
            &child_symbols,
            budget,
            &mut Vec::new(),
            &mut splits,
        );
        // New meanings are collected here and added at the end, since their children are borrowed from
        // `self.meanings`.  This finds the same meanings in the same order: children always cost less than `cost`, so
        // the new meanings are never children here.
        let mut new_values: IndexSet<S::Value, RandomState> =
            IndexSet::with_hasher(RandomState::new());
        let mut new_children: Vec<MeaningId> = Vec::new();
        let mut output = S::Value::default();
        let mut child_values: Vec<&S::Value> = Vec::with_capacity(child_symbols.len());
        let mut positions: Vec<usize> = vec![0; child_symbols.len()];
        for split in &splits {
            let pools: Vec<Range<usize>> = child_symbols
                .iter()
                .zip(split)
                .map(|(symbol, &child_cost)| self.meanings[symbol.index()].level(child_cost))
                .collect();
            if pools.iter().any(|pool| pool.is_empty()) {
                continue;
            }
            for (position, pool) in positions.iter_mut().zip(&pools) {
                *position = pool.start;
            }
            // every combination of one child from each pool, with the last child changing fastest
            loop {
                child_values.clear();
                for (symbol, &position) in child_symbols.iter().zip(&positions) {
                    let value = self.meanings[symbol.index()]
                        .values
                        .get_index(position)
                        .expect("pools hold positions of known meanings");
                    child_values.push(value);
                }
                self.num_candidates += 1;
                match self.semantics.apply_rule(rule, &child_values, &mut output) {
                    Ok(()) => {
                        let is_new = !self.meanings[lhs.index()].values.contains(&output)
                            && !new_values.contains(&output);
                        if is_new {
                            new_values.insert(mem::take(&mut output));
                            new_children
                                .extend(positions.iter().map(|&position| meaning_id(position)));
                        }
                    }
                    Err(error) => {
                        if self.errors == ErrorHandling::Fail {
                            return Err(EnumeratorError::Evaluation { rule, error });
                        }
                    }
                }
                if !advance(&mut positions, &pools) {
                    break;
                }
            }
        }
        self.store_all(lhs, cost, rule, new_values, &new_children);
        Ok(())
    }

    /// Records new meanings of `lhs` with minimal cost `cost` and `rule` at the top, in order.  `children` holds the
    /// children of each, one after the other.
    fn store_all(
        &mut self,
        lhs: SymbolId,
        cost: Cost,
        rule: RuleId,
        values: IndexSet<S::Value, RandomState>,
        children: &[MeaningId],
    ) {
        let arity = self.grammar.rule(rule).rhs().len();
        for (position, value) in values.into_iter().enumerate() {
            let children_start = self.children.len();
            self.children
                .extend_from_slice(&children[position * arity..(position + 1) * arity]);
            self.store(lhs, value, cost, rule, children_start);
        }
    }

    /// Records a new meaning of a terminal rule.
    fn add(
        &mut self,
        lhs: SymbolId,
        value: S::Value,
        cost: Cost,
        rule: RuleId,
        children: &[MeaningId],
    ) {
        let children_start = self.children.len();
        self.children.extend_from_slice(children);
        self.store(lhs, value, cost, rule, children_start);
    }

    /// Records a new meaning, whose children are already in `self.children` from `children_start`.
    fn store(
        &mut self,
        lhs: SymbolId,
        value: S::Value,
        cost: Cost,
        rule: RuleId,
        children_start: usize,
    ) {
        let meanings = &mut self.meanings[lhs.index()];
        let (position, is_new) = meanings.values.insert_full(value);
        assert!(is_new, "only new meanings are stored");
        meanings.states.push(StoredState {
            cost,
            rule,
            children_start,
        });
        // levels are processed in increasing order of cost for each symbol, so this keeps `level_costs` sorted
        if meanings.level_costs.last() != Some(&cost) {
            meanings.level_costs.push(cost);
            meanings.level_starts.push(position);
        }
    }

    /// Handles an error in computing a meaning, according to `self.errors`.
    fn handle(&self, rule: RuleId, error: EvalError) -> Result<(), EnumeratorError> {
        match self.errors {
            ErrorHandling::Fail => Err(EnumeratorError::Evaluation { rule, error }),
            ErrorHandling::Skip => Ok(()),
        }
    }
}

/// Chunks of candidates have at least this many, so that handing out a chunk to a thread (about a microsecond) costs
/// little next to computing its candidates.  Rules with fewer than two chunks' worth are expanded on one thread.
///
/// This is deliberately small: how long a candidate takes depends on the semantics (e.g. a few hundred nanoseconds
/// over a small universe, but milliseconds over a large one), and in large universes even rules with few candidates
/// are worth splitting.
const MIN_CHUNK_SIZE: usize = 16;

/// The candidates of a rule are split into this many chunks per thread, so that threads that finish early can take
/// more work (chunks differ in how many new meanings they find, and so in how long they take).
const CHUNKS_PER_THREAD: usize = 8;

/// The candidates of one way of splitting a budget among the children of a rule: every combination of one meaning from
/// each pool.
struct CandidateBlock {
    /// For each child, the positions of the meanings of its cost.
    pools: Vec<Range<usize>>,
    /// The position of the block's first candidate among all candidates of the rule.
    start: usize,
}

/// What a chunk of candidates found: the meanings that were not known before (and not found earlier in the chunk), in
/// the order in which they were found, with their children.
struct ChunkResult<V> {
    values: IndexSet<V, RandomState>,
    children: Vec<MeaningId>,
    num_candidates: u64,
}

/// Parallel enumeration, available when the semantics can be shared between threads (`Sync`) and its values can be
/// both shared and sent between them (`Sync + Send`).
impl<S> AdditiveCostEnumerator<S>
where
    S: Semantics + Sync,
    S::Value: Send + Sync,
{
    /// Like [`run`](Self::run), but computes the meanings of the candidates of each rule on several threads: those of
    /// the current [rayon] thread pool (by default, one per CPU; see [`rayon::ThreadPool::install`] to choose).
    ///
    /// The results are exactly those of `run`: the new meanings found by the threads are merged in the order in which
    /// `run` would have found them, so the same meanings get the same positions and minimal expressions.  The only
    /// difference is that, after an error, [`num_candidates`](Self::num_candidates) may count candidates that `run`
    /// would not have reached.
    ///
    /// # Errors
    ///
    /// As for [`run`](Self::run).
    pub fn run_parallel(&mut self, max_cost: Cost) -> Result<(), EnumeratorError> {
        self.run_with(max_cost, Self::expand_rule_parallel)
    }

    /// Like [`expand_rule`](Self::expand_rule), but computes the candidates' meanings in chunks, on several threads.
    ///
    /// Each chunk is a contiguous range of the candidates, in the order in which `expand_rule` visits them.  Each
    /// thread only reads the known meanings, and keeps the new meanings of its chunk (in order) to itself.  The chunks'
    /// results are then merged in order, keeping the first occurrence of each meaning, which is exactly what
    /// `expand_rule` would have kept.
    fn expand_rule_parallel(&mut self, rule: RuleId, cost: Cost) -> Result<(), EnumeratorError> {
        let Some(budget) = cost.checked_sub(self.rule_costs[rule.index()]) else {
            return Ok(());
        };
        let child_symbols: Vec<SymbolId> = self.grammar.rule(rule).rhs().to_vec();
        if child_symbols.is_empty() {
            return self.expand_rule(rule, cost);
        }
        let mut splits: Vec<Vec<Cost>> = Vec::new();
        split_cost(
            &self.meanings,
            &child_symbols,
            budget,
            &mut Vec::new(),
            &mut splits,
        );
        let mut blocks: Vec<CandidateBlock> = Vec::new();
        let mut num_candidates = 0;
        for split in &splits {
            let pools: Vec<Range<usize>> = child_symbols
                .iter()
                .zip(split)
                .map(|(symbol, &child_cost)| self.meanings[symbol.index()].level(child_cost))
                .collect();
            let block_size: usize = pools.iter().map(ExactSizeIterator::len).product();
            if block_size > 0 {
                blocks.push(CandidateBlock {
                    pools,
                    start: num_candidates,
                });
                num_candidates += block_size;
            }
        }
        let num_threads = rayon::current_num_threads();
        if num_threads == 1 || num_candidates < 2 * MIN_CHUNK_SIZE {
            return self.expand_rule(rule, cost);
        }

        let chunk_size = num_candidates
            .div_ceil(num_threads * CHUNKS_PER_THREAD)
            .max(MIN_CHUNK_SIZE);
        let chunk_starts: Vec<usize> = (0..num_candidates).step_by(chunk_size).collect();
        let results: Vec<Result<ChunkResult<S::Value>, EnumeratorError>> = {
            use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

            // Threads may share `&Self` because it is `Sync` (all its parts are).  `collect` keeps the chunks' order.
            let enumerator: &Self = self;
            chunk_starts
                .par_iter()
                .map(|&start| {
                    let end = num_candidates.min(start + chunk_size);
                    enumerator.evaluate_chunk(rule, &child_symbols, &blocks, start..end)
                })
                .collect()
        };

        let mut new_values: IndexSet<S::Value, RandomState> =
            IndexSet::with_hasher(RandomState::new());
        let mut new_children: Vec<MeaningId> = Vec::new();
        let arity = child_symbols.len();
        for result in results {
            let chunk = result?;
            self.num_candidates += chunk.num_candidates;
            for (position, value) in chunk.values.into_iter().enumerate() {
                // a meaning may also have been found by an earlier chunk, which then keeps it
                if !new_values.contains(&value) {
                    new_values.insert(value);
                    new_children.extend_from_slice(
                        &chunk.children[position * arity..(position + 1) * arity],
                    );
                }
            }
        }
        let lhs = self.grammar.rule(rule).lhs();
        self.store_all(lhs, cost, rule, new_values, &new_children);
        Ok(())
    }

    /// Computes the meanings of a range of the candidates of a rule (numbered in the order in which `expand_rule`
    /// visits them), and returns those that are new, in order.  Only reads `self`, so it can run on any thread.
    fn evaluate_chunk(
        &self,
        rule: RuleId,
        child_symbols: &[SymbolId],
        blocks: &[CandidateBlock],
        candidates: Range<usize>,
    ) -> Result<ChunkResult<S::Value>, EnumeratorError> {
        let known = &self.meanings[self.grammar.rule(rule).lhs().index()].values;
        let mut result = ChunkResult {
            values: IndexSet::with_hasher(RandomState::new()),
            children: Vec::new(),
            num_candidates: 0,
        };
        // the block holding the first candidate, and the positions of that candidate's children
        let mut block = blocks.partition_point(|block| block.start <= candidates.start) - 1;
        let mut positions: Vec<usize> = vec![0; child_symbols.len()];
        decode(
            &blocks[block].pools,
            candidates.start - blocks[block].start,
            &mut positions,
        );
        let mut output = S::Value::default();
        let mut child_values: Vec<&S::Value> = Vec::with_capacity(child_symbols.len());
        for _ in candidates {
            child_values.clear();
            for (symbol, &position) in child_symbols.iter().zip(&positions) {
                let value = self.meanings[symbol.index()]
                    .values
                    .get_index(position)
                    .expect("pools hold positions of known meanings");
                child_values.push(value);
            }
            result.num_candidates += 1;
            match self.semantics.apply_rule(rule, &child_values, &mut output) {
                Ok(()) => {
                    if !known.contains(&output) && !result.values.contains(&output) {
                        result.values.insert(mem::take(&mut output));
                        result
                            .children
                            .extend(positions.iter().map(|&position| meaning_id(position)));
                    }
                }
                Err(error) => {
                    if self.errors == ErrorHandling::Fail {
                        return Err(EnumeratorError::Evaluation { rule, error });
                    }
                }
            }
            if !advance(&mut positions, &blocks[block].pools) && block + 1 < blocks.len() {
                // on to the first candidate of the next block
                block += 1;
                for (position, pool) in positions.iter_mut().zip(&blocks[block].pools) {
                    *position = pool.start;
                }
            }
        }
        Ok(result)
    }
}

/// Sets `positions` to the `offset`-th combination of one position from each pool, in the order of [`advance`] (the
/// last changing fastest).
fn decode(pools: &[Range<usize>], mut offset: usize, positions: &mut [usize]) {
    for (position, pool) in positions.iter_mut().zip(pools).rev() {
        *position = pool.start + offset % pool.len();
        offset /= pool.len();
    }
}

/// Converts a position among the meanings of a symbol to a [`MeaningId`].
fn meaning_id(position: usize) -> MeaningId {
    MeaningId(u32::try_from(position).expect("a symbol has fewer than 2^32 meanings"))
}

/// Moves `positions` to the next combination of one position from each pool (the last changing fastest), returning
/// `false` once every combination has been visited.
fn advance(positions: &mut [usize], pools: &[Range<usize>]) -> bool {
    for (position, pool) in positions.iter_mut().zip(pools).rev() {
        *position += 1;
        if *position < pool.end {
            return true;
        }
        *position = pool.start;
    }
    false
}

/// The smallest sum of one cost from each list that is greater than `threshold`, or `None` if there is none.  Each
/// list must be in increasing order, and every cost positive.
fn min_sum_above(costs: &[&[Cost]], threshold: Cost) -> Option<Cost> {
    if costs.iter().any(|list| list.is_empty()) {
        return None;
    }
    let (first, rest) = costs.split_first()?;
    if rest.is_empty() {
        let position = first.partition_point(|&cost| cost <= threshold);
        return first.get(position).copied();
    }
    let rest_minimum: Cost = rest.iter().map(|list| list[0]).sum();
    let mut best: Option<Cost> = None;
    for &first_cost in first.iter() {
        if best.is_some_and(|best| first_cost + rest_minimum >= best) {
            // sums only grow along `first`
            break;
        }
        let candidate = if first_cost + rest_minimum > threshold {
            Some(first_cost + rest_minimum)
        } else {
            // here `first_cost <= threshold`, so this does not underflow
            min_sum_above(rest, threshold - first_cost).map(|rest_sum| first_cost + rest_sum)
        };
        if let Some(candidate) = candidate
            && best.is_none_or(|best| candidate < best)
        {
            best = Some(candidate);
        }
    }
    best
}

/// Finds every way of splitting `budget` among children of the given symbols, such that each child is assigned a
/// cost at which its symbol has known meanings, in the order in which the Python enumerator tries them (increasing
/// costs of earlier children first).
fn split_cost<V>(
    meanings: &[SymbolMeanings<V>],
    child_symbols: &[SymbolId],
    budget: Cost,
    current: &mut Vec<Cost>,
    splits: &mut Vec<Vec<Cost>>,
) {
    let Some((first, rest)) = child_symbols.split_first() else {
        return;
    };
    let first_meanings = &meanings[first.index()];
    if rest.is_empty() {
        if !first_meanings.level(budget).is_empty() {
            current.push(budget);
            splits.push(current.clone());
            current.pop();
        }
        return;
    }
    // the rest of the children cost at least this much
    let mut rest_minimum: Cost = 0;
    for symbol in rest {
        let Some(&cheapest) = meanings[symbol.index()].level_costs.first() else {
            return;
        };
        rest_minimum += cheapest;
    }
    for &first_cost in &first_meanings.level_costs {
        if first_cost + rest_minimum > budget {
            break;
        }
        current.push(first_cost);
        split_cost(meanings, rest, budget - first_cost, current, splits);
        current.pop();
    }
}

/// Computes the context cost of every symbol (see [`AdditiveCostEnumerator::context_cost`]).
///
/// First, the smallest cost of any expression of each symbol is computed bottom-up, and then the context costs
/// top-down from the target.  Both are shortest-path problems with positive costs, solved by iterating to a fixed
/// point (Bellman-Ford).
fn compute_context_costs(
    grammar: &Grammar,
    rule_costs: &[Cost],
    target: SymbolId,
) -> Vec<Option<Cost>> {
    let num_symbols = grammar.symbols().len();
    let mut smallest: Vec<Option<Cost>> = vec![None; num_symbols];
    let mut changed = true;
    while changed {
        changed = false;
        for (rule, &rule_cost) in grammar.rules().iter().zip(rule_costs) {
            let children_cost: Option<Cost> =
                rule.rhs().iter().map(|child| smallest[child.index()]).sum();
            let Some(children_cost) = children_cost else {
                continue;
            };
            let total = rule_cost + children_cost;
            if smallest[rule.lhs().index()].is_none_or(|current| total < current) {
                smallest[rule.lhs().index()] = Some(total);
                changed = true;
            }
        }
    }

    let mut context: Vec<Option<Cost>> = vec![None; num_symbols];
    context[target.index()] = Some(0);
    changed = true;
    while changed {
        changed = false;
        for (rule, &rule_cost) in grammar.rules().iter().zip(rule_costs) {
            let Some(parent_context) = context[rule.lhs().index()] else {
                continue;
            };
            let children_cost: Option<Cost> =
                rule.rhs().iter().map(|child| smallest[child.index()]).sum();
            let Some(children_cost) = children_cost else {
                continue;
            };
            for child in rule.rhs() {
                let child_smallest = smallest[child.index()].expect("checked above");
                // the rule, the other children at their cheapest, and the context of the rule's left-hand side
                let total = rule_cost + children_cost - child_smallest + parent_context;
                if context[child.index()].is_none_or(|current| total < current) {
                    context[child.index()] = Some(total);
                    changed = true;
                }
            }
        }
    }
    context
}

/// Orders the rules that can be part of an expression of the target as the Python enumerator does: grouped by
/// left-hand side (in the order in which left-hand sides first appear), then sorted by decreasing context cost of
/// their left-hand side (so that, at a given priority, their costs increase), keeping the grouped order among equals.
fn order_rules(grammar: &Grammar, context_costs: &[Option<Cost>]) -> Vec<OrderedRule> {
    let mut lhs_order: Vec<SymbolId> = Vec::new();
    for rule in grammar.rules() {
        if !lhs_order.contains(&rule.lhs()) {
            lhs_order.push(rule.lhs());
        }
    }
    let mut ordered: Vec<OrderedRule> = Vec::new();
    for lhs in lhs_order {
        let Some(context_cost) = context_costs[lhs.index()] else {
            continue;
        };
        let rules_of_lhs = grammar
            .rule_ids()
            .filter(|&rule| grammar.rule(rule).lhs() == lhs);
        for rule in rules_of_lhs {
            ordered.push(OrderedRule { rule, context_cost });
        }
    }
    // a stable sort, so rules with equal context costs keep their grouped order
    ordered.sort_by_key(|ordered_rule| Reverse(ordered_rule.context_cost));
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_sum_above_finds_the_smallest_larger_sum() {
        let first: &[Cost] = &[1, 4, 9];
        let second: &[Cost] = &[2, 3];
        assert_eq!(min_sum_above(&[first, second], 0), Some(3));
        assert_eq!(min_sum_above(&[first, second], 4), Some(6));
        assert_eq!(min_sum_above(&[first, second], 12), None);
        assert_eq!(min_sum_above(&[first, &[]], 0), None);
    }

    #[test]
    fn decode_finds_the_combination_that_advance_reaches() {
        let pools = [0..2, 5..8, 10..12];
        let mut positions = vec![0, 5, 10];
        for offset in 0..12 {
            let mut decoded = vec![0; 3];
            decode(&pools, offset, &mut decoded);
            assert_eq!(decoded, positions, "at offset {offset}");
            advance(&mut positions, &pools);
        }
    }

    #[test]
    fn advance_visits_every_combination_with_the_last_changing_fastest() {
        let pools = [0..2, 5..7];
        let mut positions = vec![0, 5];
        let mut visited = vec![positions.clone()];
        while advance(&mut positions, &pools) {
            visited.push(positions.clone());
        }
        assert_eq!(
            visited,
            vec![vec![0, 5], vec![0, 6], vec![1, 5], vec![1, 6]]
        );
    }
}
