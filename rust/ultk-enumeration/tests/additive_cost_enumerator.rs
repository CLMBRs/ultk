//! Tests of `AdditiveCostEnumerator` against brute-force enumeration, mirroring `src/tests/test_enumeration.py`.

use std::collections::HashMap;

use ultk_enumeration::{
    AdditiveCostEnumerator, ClosureSemantics, Cost, EnumeratorOptions, Grammar, RuleId, SymbolId,
    Target, UNBOUNDED, rule,
};

/// The rules of a grammar of Boolean functions of three variables, whose meanings are truth tables: bit `i` is the
/// value for the assignment whose binary digits are `i`.
struct BooleanGrammar {
    grammar: Grammar,
    and: RuleId,
    or: RuleId,
    not: RuleId,
    variables: [RuleId; 3],
}

fn boolean_grammar() -> BooleanGrammar {
    let mut grammar = Grammar::new("bool");
    let boolean = grammar.start();
    let and = grammar
        .add_rule("and", boolean, &[boolean, boolean])
        .expect("a new rule");
    let or = grammar
        .add_rule("or", boolean, &[boolean, boolean])
        .expect("a new rule");
    let not = grammar
        .add_rule("not", boolean, &[boolean])
        .expect("a new rule");
    let variables = [0, 1, 2].map(|variable| {
        grammar
            .add_rule(&format!("x{variable}"), boolean, &[])
            .expect("a new rule")
    });
    BooleanGrammar {
        grammar,
        and,
        or,
        not,
        variables,
    }
}

/// The truth table of variable `variable` of three.
fn truth_table(variable: usize) -> u8 {
    let mut table = 0;
    for assignment in 0..8 {
        if assignment >> variable & 1 == 1 {
            table |= 1 << assignment;
        }
    }
    table
}

fn boolean_semantics(rules: &BooleanGrammar) -> ClosureSemantics<u8> {
    let mut semantics = ClosureSemantics::new(&rules.grammar);
    semantics.set_rule(rules.and, rule!(|p, q| p & q));
    semantics.set_rule(rules.or, rule!(|p, q| p | q));
    semantics.set_rule(rules.not, rule!(|p| !p));
    for (variable, &rule) in rules.variables.iter().enumerate() {
        semantics.set_terminal(rule, move || truth_table(variable));
    }
    semantics
}

/// The minimal cost of every Boolean function of three variables with an expression costing at most `max_cost`,
/// found by building every expression (not just one per meaning).
fn brute_force_boolean_costs(rule_costs: &[Cost], max_cost: Cost) -> HashMap<u8, Cost> {
    let rules = boolean_grammar();
    let cost_of = |rule: RuleId| rule_costs[rule.index()];
    // every value of every expression of each cost, with repetitions
    let mut values: Vec<Vec<u8>> = vec![Vec::new(); max_cost as usize + 1];
    for cost in 1..=max_cost {
        let mut found: Vec<u8> = Vec::new();
        for (variable, &rule) in rules.variables.iter().enumerate() {
            if cost_of(rule) == cost {
                found.push(truth_table(variable));
            }
        }
        if let Some(budget) = cost.checked_sub(cost_of(rules.not)) {
            for &value in &values[budget as usize] {
                found.push(!value);
            }
        }
        for (rule, combine) in [(rules.and, 0), (rules.or, 1)] {
            let Some(budget) = cost.checked_sub(cost_of(rule)) else {
                continue;
            };
            for left_cost in 0..=budget {
                let right_cost = budget - left_cost;
                for &left in &values[left_cost as usize] {
                    for &right in &values[right_cost as usize] {
                        found.push(if combine == 0 {
                            left & right
                        } else {
                            left | right
                        });
                    }
                }
            }
        }
        values[cost as usize] = found;
    }
    let mut minimal: HashMap<u8, Cost> = HashMap::new();
    for (cost, found) in values.iter().enumerate() {
        for &value in found {
            minimal.entry(value).or_insert(cost as Cost);
        }
    }
    minimal
}

fn enumerated_boolean_costs(rule_costs: &[Cost], max_cost: Cost) -> HashMap<u8, Cost> {
    let rules = boolean_grammar();
    let semantics = boolean_semantics(&rules);
    let boolean = rules.grammar.start();
    let options = EnumeratorOptions {
        rule_costs: Some(rule_costs.to_vec()),
        ..EnumeratorOptions::default()
    };
    let mut enumerator =
        AdditiveCostEnumerator::new(rules.grammar, semantics, options).expect("valid options");
    enumerator.run(max_cost).expect("no evaluation errors");
    let meanings = enumerator.meanings(boolean);
    meanings
        .map(|(meaning, &value)| (value, enumerator.state(boolean, meaning).cost))
        .collect()
}

#[test]
fn unit_costs_agree_with_brute_force() {
    let unit_costs = [1; 6];
    let expected = brute_force_boolean_costs(&unit_costs, 7);
    assert_eq!(enumerated_boolean_costs(&unit_costs, 7), expected);
}

#[test]
fn sparse_costs_agree_with_brute_force() {
    // and, or, not, x0, x1, x2: large costs, of which only a few sums occur
    let costs = [11, 17, 3, 10, 13, 29];
    let expected = brute_force_boolean_costs(&costs, 60);
    assert_eq!(enumerated_boolean_costs(&costs, 60), expected);
}

#[test]
fn saturation_finds_every_boolean_function() {
    let rules = boolean_grammar();
    let semantics = boolean_semantics(&rules);
    let boolean = rules.grammar.start();
    let mut enumerator =
        AdditiveCostEnumerator::new(rules.grammar, semantics, EnumeratorOptions::default())
            .expect("valid options");
    assert!(
        !enumerator.is_saturated(),
        "a fresh enumerator has found nothing yet"
    );
    enumerator.run(5).expect("no evaluation errors");
    assert!(!enumerator.is_saturated());
    enumerator.run(UNBOUNDED).expect("no evaluation errors");
    assert!(enumerator.is_saturated());
    assert_eq!(enumerator.completed_cost(), UNBOUNDED);
    assert_eq!(enumerator.num_meanings(boolean), 256);
}

#[test]
fn zero_rule_costs_are_rejected() {
    let rules = boolean_grammar();
    let semantics = boolean_semantics(&rules);
    let options = EnumeratorOptions {
        rule_costs: Some(vec![1, 1, 0, 1, 1, 1]),
        ..EnumeratorOptions::default()
    };
    assert!(AdditiveCostEnumerator::new(rules.grammar, semantics, options).is_err());
}

/// A meaning in the numbers grammar: a truth value or a number for each referent `0..4`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
enum NumberValue {
    #[default]
    Empty,
    Truth([bool; 4]),
    Number([i64; 4]),
}

/// The numbers grammar of `test_enumeration.py` (`>`, `+`, `n` and the constants 0 to 3), plus a symbol `str` that
/// cannot be part of an expression of the start symbol.
fn numbers_grammar() -> (Grammar, ClosureSemantics<NumberValue>) {
    let mut grammar = Grammar::new("bool");
    let boolean = grammar.start();
    let number = grammar.symbol("int");
    let text = grammar.symbol("str");
    let greater = grammar
        .add_rule(">", boolean, &[number, number])
        .expect("a new rule");
    let plus = grammar
        .add_rule("+", number, &[number, number])
        .expect("a new rule");
    let referent = grammar.add_rule("n", number, &[]).expect("a new rule");
    let constants: Vec<RuleId> = (0..4)
        .map(|constant| {
            grammar
                .add_rule(&constant.to_string(), number, &[])
                .expect("a new rule")
        })
        .collect();
    let s = grammar.add_rule("s", text, &[]).expect("a new rule");
    let double = grammar
        .add_rule("double", text, &[text])
        .expect("a new rule");

    let mut semantics = ClosureSemantics::new(&grammar);
    semantics.set_rule(
        greater,
        rule!(|NumberValue::Number(x), NumberValue::Number(y)| {
            NumberValue::Truth(std::array::from_fn(|referent| x[referent] > y[referent]))
        }),
    );
    semantics.set_rule(
        plus,
        rule!(|NumberValue::Number(x), NumberValue::Number(y)| {
            NumberValue::Number(std::array::from_fn(|referent| x[referent] + y[referent]))
        }),
    );
    semantics.set_terminal(referent, || NumberValue::Number([0, 1, 2, 3]));
    for (constant, &rule) in constants.iter().enumerate() {
        semantics.set_terminal(rule, move || NumberValue::Number([constant as i64; 4]));
    }
    // strings are represented by their lengths
    semantics.set_terminal(s, || NumberValue::Number([1; 4]));
    semantics.set_rule(
        double,
        rule!(|NumberValue::Number(x)| NumberValue::Number(x.map(|length| 2 * length))),
    );
    (grammar, semantics)
}

fn numbers_enumerator(
    target: Target,
    max_cost: Cost,
) -> AdditiveCostEnumerator<ClosureSemantics<NumberValue>> {
    let (grammar, semantics) = numbers_grammar();
    let options = EnumeratorOptions {
        target,
        ..EnumeratorOptions::default()
    };
    let mut enumerator =
        AdditiveCostEnumerator::new(grammar, semantics, options).expect("valid options");
    enumerator.run(max_cost).expect("no evaluation errors");
    enumerator
}

/// Every meaning of a symbol, with its cost and minimal expression, in the order found.
fn found(
    enumerator: &AdditiveCostEnumerator<ClosureSemantics<NumberValue>>,
    symbol: SymbolId,
) -> Vec<(NumberValue, Cost, String)> {
    let meanings = enumerator.meanings(symbol);
    meanings
        .map(|(meaning, value)| {
            let cost = enumerator.state(symbol, meaning).cost;
            (value.clone(), cost, enumerator.expression(symbol, meaning))
        })
        .collect()
}

#[test]
fn target_finds_the_same_meanings_and_expressions_of_the_start_symbol() {
    let targeted = numbers_enumerator(Target::StartSymbol, 9);
    let full = numbers_enumerator(Target::AllSymbols, 9);
    let boolean = targeted.grammar().start();
    let number = targeted.grammar().find_symbol("int").expect("a symbol");
    let text = targeted.grammar().find_symbol("str").expect("a symbol");

    assert_eq!(found(&targeted, boolean), found(&full, boolean));
    // with unit costs, a number needs `>` and another number to become a truth value
    assert_eq!(targeted.context_cost(number), Some(2));
    assert_eq!(targeted.completed_cost_of(number), Some(7));
    let all_numbers = found(&full, number);
    let needed_numbers: Vec<_> = all_numbers
        .iter()
        .filter(|(_, cost, _)| *cost <= 7)
        .cloned()
        .collect();
    assert_eq!(found(&targeted, number), needed_numbers);
    assert!(needed_numbers.len() < all_numbers.len());
    // a symbol that cannot be part of a truth value is skipped
    assert_eq!(targeted.context_cost(text), None);
    assert_eq!(targeted.num_meanings(text), 0);
    assert!(full.num_meanings(text) > 0);
}

#[test]
fn resuming_finds_the_same_meanings() {
    let (grammar, semantics) = numbers_grammar();
    let boolean = grammar.start();
    let mut resumed = AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
        .expect("valid options");
    for max_cost in [2, 3, 6, 9] {
        resumed.run(max_cost).expect("no evaluation errors");
    }
    let fresh = numbers_enumerator(Target::StartSymbol, 9);
    assert_eq!(found(&resumed, boolean), found(&fresh, boolean));
}

/// Boolean functions of four variables (65,536 of them, so unlike three variables, enumeration does not saturate
/// quickly), whose meanings are truth tables.
fn four_variable_enumerator() -> AdditiveCostEnumerator<ClosureSemantics<u16>> {
    let mut grammar = Grammar::new("bool");
    let boolean = grammar.start();
    let and = grammar
        .add_rule("and", boolean, &[boolean, boolean])
        .expect("a new rule");
    let or = grammar
        .add_rule("or", boolean, &[boolean, boolean])
        .expect("a new rule");
    let not = grammar
        .add_rule("not", boolean, &[boolean])
        .expect("a new rule");
    let variables: Vec<RuleId> = (0..4)
        .map(|variable| {
            let name = format!("x{variable}");
            grammar.add_rule(&name, boolean, &[]).expect("a new rule")
        })
        .collect();
    let mut semantics = ClosureSemantics::new(&grammar);
    semantics.set_rule(and, rule!(|p, q| p & q));
    semantics.set_rule(or, rule!(|p, q| p | q));
    semantics.set_rule(not, rule!(|p| !p));
    for (variable, &rule) in variables.iter().enumerate() {
        let mut table: u16 = 0;
        for assignment in 0..16 {
            if assignment >> variable & 1 == 1 {
                table |= 1 << assignment;
            }
        }
        semantics.set_terminal(rule, move || table);
    }
    AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
        .expect("valid options")
}

#[test]
fn run_parallel_finds_exactly_what_run_finds() {
    const MAX_COST: Cost = 12;
    let mut sequential = four_variable_enumerator();
    sequential.run(MAX_COST).expect("no evaluation errors");
    let mut parallel = four_variable_enumerator();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("a thread pool");
    pool.install(|| parallel.run_parallel(MAX_COST))
        .expect("no evaluation errors");

    let boolean = sequential.grammar().start();
    let found = |enumerator: &AdditiveCostEnumerator<ClosureSemantics<u16>>| {
        let meanings = enumerator.meanings(boolean);
        let found: Vec<(u16, Cost, String)> = meanings
            .map(|(meaning, &value)| {
                let cost = enumerator.state(boolean, meaning).cost;
                (value, cost, enumerator.expression(boolean, meaning))
            })
            .collect();
        found
    };
    assert_eq!(found(&parallel), found(&sequential));
    assert_eq!(parallel.num_candidates(), sequential.num_candidates());
    assert!(
        sequential.num_candidates() > 100_000,
        "the largest rules need enough candidates to be split among threads, got {}",
        sequential.num_candidates()
    );
}

#[test]
fn rule_macro_supports_fallible_rules() {
    use ultk_enumeration::{EvalError, Semantics};

    let mut grammar = Grammar::new("int");
    let number = grammar.start();
    let divide = grammar
        .add_rule("/", number, &[number, number])
        .expect("a new rule");
    let mut semantics: ClosureSemantics<i64> = ClosureSemantics::new(&grammar);
    semantics.try_set_rule(
        divide,
        rule!(|x, y| x.checked_div(*y).ok_or(EvalError::Undefined)),
    );
    let mut output = 0;
    assert_eq!(semantics.apply_rule(divide, &[&7, &2], &mut output), Ok(()));
    assert_eq!(output, 3);
    assert_eq!(
        semantics.apply_rule(divide, &[&7, &0], &mut output),
        Err(EvalError::Undefined)
    );
}

#[test]
#[should_panic(expected = "wrong number or symbols")]
fn rule_macro_panics_on_children_of_the_wrong_symbol() {
    use ultk_enumeration::Semantics;

    let (grammar, semantics) = numbers_grammar();
    let greater = grammar.find_rule(">").expect("a rule");
    let truth = NumberValue::Truth([true; 4]);
    let mut output = NumberValue::default();
    let _ = semantics.apply_rule(greater, &[&truth, &truth], &mut output);
}
