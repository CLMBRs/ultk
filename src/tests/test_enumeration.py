from collections import defaultdict
from itertools import product
from typing import Any, Callable

import math
from fractions import Fraction

import pytest

from ultk.language.grammar.enumeration import (
    CostFunction,
    GeneralCostEnumerator,
    AdditiveCostEnumerator,
    additive_cost,
    depth_cost,
    negative_log_probability,
    unit_cost,
)
from ultk.language.grammar.grammar import Grammar, Rule
from ultk.language.semantics import Referent, Universe


def brute_force_costs(
    grammar: Grammar,
    universe: Universe,
    max_cost: int,
    cost: Callable[[Rule], int] = unit_cost,
) -> dict[Any, dict[tuple, int]]:
    """Get the minimal cost of every meaning of every LHS, by enumerating _all_ expressions up to `max_cost`,
    without any semantic deduplication."""
    # lhs -> cost -> list of values of all expressions of that cost
    values: dict[Any, dict[int, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    rules = grammar.get_all_rules()
    for total in range(1, max_cost + 1):
        for rule in rules:
            budget = total - cost(rule)
            if rule.rhs is None:
                if budget == 0:
                    values[rule.lhs][total].append(
                        tuple(rule.func(referent) for referent in universe.referents)
                    )
                continue
            for child_costs in product(range(1, budget + 1), repeat=len(rule.rhs)):
                if sum(child_costs) != budget:
                    continue
                pools = [
                    values[child_lhs][child_cost]
                    for child_lhs, child_cost in zip(rule.rhs, child_costs)
                ]
                for children in product(*pools):
                    values[rule.lhs][total].append(tuple(map(rule.func, *children)))
    min_costs: dict[Any, dict[tuple, int]] = defaultdict(dict)
    for lhs in values:
        for total in sorted(values[lhs]):
            for value in values[lhs][total]:
                min_costs[lhs].setdefault(value, total)
    return min_costs


def brute_force_costs_by_size(
    grammar: Grammar, universe: Universe, max_size: int, combine: CostFunction
) -> dict[Any, dict[tuple, float]]:
    """Get the minimal cost, under any cost function, of every meaning of every LHS among _all_ expressions with at most
    `max_size` nodes, without any semantic deduplication."""
    # lhs -> size -> list of (value, cost) of all expressions with that many nodes
    expressions: dict[Any, dict[int, list[tuple[tuple, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for size in range(1, max_size + 1):
        for rule in grammar.get_all_rules():
            if rule.rhs is None:
                if size == 1:
                    value = tuple(
                        rule.func(referent) for referent in universe.referents
                    )
                    expressions[rule.lhs][1].append((value, combine(rule, ())))
                continue
            for child_sizes in product(range(1, size), repeat=len(rule.rhs)):
                if sum(child_sizes) != size - 1:
                    continue
                pools = [
                    expressions[child_lhs][child_size]
                    for child_lhs, child_size in zip(rule.rhs, child_sizes)
                ]
                for children in product(*pools):
                    value = tuple(map(rule.func, *(child[0] for child in children)))
                    cost = combine(rule, [child[1] for child in children])
                    expressions[rule.lhs][size].append((value, cost))
    min_costs: dict[Any, dict[tuple, float]] = defaultdict(dict)
    for lhs, by_size in expressions.items():
        for found in by_size.values():
            for value, cost in found:
                if cost < min_costs[lhs].get(value, math.inf):
                    min_costs[lhs][value] = cost
    return min_costs


def enumerated_costs(
    enumerator: AdditiveCostEnumerator | GeneralCostEnumerator, lhs: Any
) -> dict[tuple, float]:
    return {
        meaning.mapping: cost for meaning, cost in enumerator.get_costs(lhs).items()
    }


class TestEnumeration:
    # Boolean functions of three variables
    boolean_universe = Universe(
        tuple(
            Referent("".join(str(int(bit)) for bit in bits), {"bits": bits})
            for bits in product((False, True), repeat=3)
        )
    )
    boolean_grammar = Grammar(bool)
    boolean_grammar.add_rule(Rule("and", bool, (bool, bool), lambda p, q: p and q))
    boolean_grammar.add_rule(Rule("or", bool, (bool, bool), lambda p, q: p or q))
    boolean_grammar.add_rule(Rule("not", bool, (bool,), lambda p: not p))
    for idx in range(3):
        boolean_grammar.add_rule(
            Rule(f"x{idx}", bool, None, lambda referent, idx=idx: referent.bits[idx])
        )

    # a grammar with two types, as in test_grammar.py
    numbers_universe = Universe(
        tuple(Referent(str(num), {"num": num}) for num in range(4))
    )
    numbers_grammar = Grammar(bool)
    numbers_grammar.add_rule(Rule(">", bool, (int, int), lambda x, y: x > y))
    numbers_grammar.add_rule(Rule("+", int, (int, int), lambda x, y: x + y))
    numbers_grammar.add_rule(Rule("n", int, None, lambda referent: referent.num))
    for num in range(4):
        numbers_grammar.add_rule(Rule(f"{num}", int, None, lambda *args, num=num: num))

    def test_minimal_costs_boolean(self):
        enumerator = AdditiveCostEnumerator(self.boolean_grammar, self.boolean_universe)
        enumerator.run(7)
        expected = brute_force_costs(self.boolean_grammar, self.boolean_universe, 7)
        assert enumerated_costs(enumerator, bool) == expected[bool]

    def test_minimal_costs_multiple_types(self):
        # with no target, every meaning of every LHS is found
        enumerator = AdditiveCostEnumerator(
            self.numbers_grammar, self.numbers_universe, target=None
        )
        enumerator.run(7)
        expected = brute_force_costs(self.numbers_grammar, self.numbers_universe, 7)
        for lhs in (bool, int):
            assert enumerated_costs(enumerator, lhs) == expected[lhs]

    def test_minimal_costs_weighted(self):
        def cost(rule: Rule) -> int:
            return {"and": 3, "or": 2, "not": 2}.get(rule.name, 1)

        enumerator = AdditiveCostEnumerator(
            self.boolean_grammar, self.boolean_universe, cost=cost
        )
        enumerator.run(9)
        expected = brute_force_costs(
            self.boolean_grammar, self.boolean_universe, 9, cost=cost
        )
        assert enumerated_costs(enumerator, bool) == expected[bool]

    def test_expressions_match_meanings(self):
        expressions = self.numbers_grammar.get_minimal_expressions(
            self.numbers_universe, max_cost=7
        )
        for meaning, expression in expressions.items():
            assert len(expression) <= 7
            # re-parse, so that the meaning is computed from scratch
            parsed = self.numbers_grammar.parse(str(expression))
            assert parsed.evaluate(self.numbers_universe) == meaning

    def test_agrees_with_get_unique_expressions(self):
        legacy = self.numbers_grammar.get_unique_expressions(
            3,
            unique_key=lambda expr: expr.evaluate(self.numbers_universe),
            compare_func=lambda e1, e2: len(e1) < len(e2),
        )
        max_length = max(len(expression) for expression in legacy.values())
        minimal = self.numbers_grammar.get_minimal_expressions(
            self.numbers_universe, max_cost=max_length
        )
        for meaning, expression in legacy.items():
            assert len(minimal[meaning]) <= len(expression)

    def test_saturation(self):
        enumerator = AdditiveCostEnumerator(self.boolean_grammar, self.boolean_universe)
        # a fresh enumerator has found nothing yet, so it cannot be saturated
        assert not enumerator.is_saturated
        enumerator.run(5)
        assert not enumerator.is_saturated
        enumerator.run(math.inf)
        assert enumerator.is_saturated
        assert enumerator.completed_cost == math.inf
        # every Boolean function of three variables is expressible
        assert len(enumerator.get_states()) == 2**8

    def test_resume(self):
        resumed = AdditiveCostEnumerator(self.numbers_grammar, self.numbers_universe)
        resumed.run(4)
        resumed.run(7)
        fresh = AdditiveCostEnumerator(self.numbers_grammar, self.numbers_universe)
        fresh.run(7)
        for lhs in (bool, int):
            assert enumerated_costs(resumed, lhs) == enumerated_costs(fresh, lhs)

    def test_max_meanings(self):
        enumerator = AdditiveCostEnumerator(self.boolean_grammar, self.boolean_universe)
        enumerator.run(1000, max_meanings=50)
        assert len(enumerator.get_states()) == 50
        # the meanings found so far still have minimal costs, and resuming finds the rest
        expected = brute_force_costs(self.boolean_grammar, self.boolean_universe, 7)
        for value, cost in enumerated_costs(enumerator, bool).items():
            assert expected[bool].get(value, cost) == cost
        enumerator.run(7)
        assert enumerated_costs(enumerator, bool) == expected[bool]

    def test_ignore_errors(self):
        grammar = Grammar(int)
        grammar.add_rule(Rule("/", int, (int, int), lambda x, y: x // y))
        grammar.add_rule(Rule("n", int, None, lambda referent: referent.num))
        grammar.add_rule(Rule("1", int, None, lambda *args: 1))
        with pytest.raises(ZeroDivisionError):
            grammar.get_minimal_expressions(self.numbers_universe, max_cost=3)
        expressions = grammar.get_minimal_expressions(
            self.numbers_universe, max_cost=3, ignore_errors=True
        )
        assert {str(expression) for expression in expressions.values()} == {
            "n",
            "1",
        }

    def test_invalid_cost(self):
        for invalid in (0, -1, math.inf):
            with pytest.raises(ValueError):
                AdditiveCostEnumerator(
                    self.boolean_grammar,
                    self.boolean_universe,
                    cost=lambda rule: invalid,
                )

    def test_sparse_costs(self):
        # large, sparse integer costs: only the costs that can occur are processed
        rule_costs = {
            "and": 1100,
            "or": 1700,
            "not": 300,
            "x0": 1000,
            "x1": 1300,
            "x2": 2900,
        }
        cost = lambda rule: rule_costs[rule.name]
        enumerator = AdditiveCostEnumerator(
            self.boolean_grammar, self.boolean_universe, cost=cost
        )
        enumerator.run(8000)
        # every rule costs at least 300, so every expression of cost at most 8000 has at most 26 nodes; but the
        # brute force only needs the expressions of the meanings found, which have at most 8 nodes here
        expected = brute_force_costs_by_size(
            self.boolean_grammar, self.boolean_universe, 8, additive_cost(cost)
        )
        found = enumerated_costs(enumerator, bool)
        assert (
            max(len(expression) for expression in enumerator.get_expressions().values())
            <= 8
        )
        for value, minimal_cost in found.items():
            assert minimal_cost == expected[bool][value]
        # and they agree with the general enumerator
        general = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=additive_cost(cost)
        )
        general.run(8000)
        assert enumerated_costs(general, bool) == found

    def test_real_valued_costs(self):
        rule_costs = {
            "and": 1.5,
            "or": 0.75,
            "not": 0.5,
            "x0": 1.0,
            "x1": 0.6,
            "x2": 1.3,
        }
        cost = lambda rule: rule_costs[rule.name]
        enumerator = AdditiveCostEnumerator(
            self.boolean_grammar, self.boolean_universe, cost=cost
        )
        enumerator.run(4.0)
        found = enumerated_costs(enumerator, bool)
        # costs are added exactly, as fractions
        assert all(
            isinstance(minimal_cost, (int, Fraction)) for minimal_cost in found.values()
        )
        # every rule costs at least 0.5, so every expression of cost at most 4 has at most 8 nodes
        expected = brute_force_costs_by_size(
            self.boolean_grammar, self.boolean_universe, 8, additive_cost(cost)
        )[bool]
        assert found.keys() == {
            value for value, c in expected.items() if c <= 4.0 + 1e-9
        }
        for value, minimal_cost in found.items():
            assert float(minimal_cost) == pytest.approx(expected[value])

    @staticmethod
    def targeted_grammar() -> Grammar:
        """The numbers grammar, plus an LHS (`str`) which cannot be part of an expression of the start symbol."""
        grammar = Grammar(bool)
        for rule in TestEnumeration.numbers_grammar.get_all_rules():
            grammar.add_rule(rule)
        grammar.add_rule(Rule("s", str, None, lambda *args: "s"))
        grammar.add_rule(Rule("double", str, (str,), lambda text: text * 2))
        return grammar

    def test_target(self):
        grammar = self.targeted_grammar()
        real_costs = {">": 1.5, "+": 0.5, "n": 1.25}
        for cost, max_cost, steps in (
            (unit_cost, 9, (3, 4, 7, 9)),
            (lambda rule: real_costs.get(rule.name, 1), 7.5, (2, 5.25, 7.5)),
        ):
            full = AdditiveCostEnumerator(
                grammar, self.numbers_universe, cost=cost, target=None
            )
            full.run(max_cost)
            targeted = AdditiveCostEnumerator(
                grammar, self.numbers_universe, cost=cost, target=bool
            )
            for step in steps:
                targeted.run(step)
            # the target's meanings, costs and minimal expressions are exactly those found without a target
            assert enumerated_costs(targeted, bool) == enumerated_costs(full, bool)
            assert [
                str(expression) for expression in targeted.get_expressions().values()
            ] == [str(expression) for expression in full.get_expressions().values()]
            # other LHSs are complete up to `get_completed_cost`, and nothing more expensive is found
            completed = targeted.get_completed_cost(int)
            assert completed == max_cost - targeted.context_cost(int)
            assert enumerated_costs(targeted, int) == {
                value: c
                for value, c in enumerated_costs(full, int).items()
                if c <= completed
            }
            assert len(enumerated_costs(targeted, int)) < len(
                enumerated_costs(full, int)
            )
            # an LHS which cannot be part of an expression of the target is skipped
            assert targeted.context_cost(str) == math.inf
            assert targeted.get_completed_cost(str) == -math.inf
            assert not targeted.get_states(str)
            assert full.get_states(str)
        # with unit costs, an int needs at least `>` and another int to become a bool
        enumerator = AdditiveCostEnumerator(grammar, self.numbers_universe, target=bool)
        assert enumerator.context_cost(bool) == 0
        assert enumerator.context_cost(int) == 2

    def test_default_target(self):
        # by default, the target is the grammar's start symbol; `target=None` means no target
        grammar = self.targeted_grammar()
        for enumerator_class in (AdditiveCostEnumerator, GeneralCostEnumerator):
            default = enumerator_class(grammar, self.numbers_universe)
            assert default.target is bool
            default.run(6)
            explicit = enumerator_class(grammar, self.numbers_universe, target=bool)
            explicit.run(6)
            for lhs in (bool, int, str):
                assert enumerated_costs(default, lhs) == enumerated_costs(explicit, lhs)
            assert (
                enumerator_class(grammar, self.numbers_universe, target=None).target
                is None
            )

    def test_target_max_meanings(self):
        grammar = self.targeted_grammar()
        targeted = AdditiveCostEnumerator(grammar, self.numbers_universe, target=bool)
        targeted.run(1000, max_meanings=5)
        assert len(targeted.get_states()) == 5
        targeted.run(8)
        full = AdditiveCostEnumerator(grammar, self.numbers_universe, target=None)
        full.run(8)
        assert enumerated_costs(targeted, bool) == enumerated_costs(full, bool)

    def test_minimal_expressions_with_target(self):
        # `Grammar.get_minimal_expressions` only enumerates what its `lhs` needs, with the same result
        grammar = self.targeted_grammar()
        expressions = grammar.get_minimal_expressions(self.numbers_universe, max_cost=7)
        full = AdditiveCostEnumerator(grammar, self.numbers_universe, target=None)
        full.run(7)
        assert [str(expression) for expression in expressions.values()] == [
            str(expression) for expression in full.get_expressions().values()
        ]


class TestGeneralCostEnumeration:
    boolean_grammar = TestEnumeration.boolean_grammar
    boolean_universe = TestEnumeration.boolean_universe
    numbers_grammar = TestEnumeration.numbers_grammar
    numbers_universe = TestEnumeration.numbers_universe

    @staticmethod
    def assert_costs_match(
        enumerated: dict[tuple, float], expected: dict[tuple, float], max_cost: float
    ):
        """The enumerated meanings are exactly the expected ones with cost at most `max_cost`, with the same costs."""
        expected = {
            value: cost for value, cost in expected.items() if cost <= max_cost + 1e-9
        }
        assert enumerated.keys() == expected.keys()
        for value, cost in enumerated.items():
            assert cost == pytest.approx(expected[value])

    def test_unit_costs_agree_with_semantic_enumerator(self):
        for grammar, universe in (
            (self.boolean_grammar, self.boolean_universe),
            (self.numbers_grammar, self.numbers_universe),
        ):
            levels = AdditiveCostEnumerator(grammar, universe)
            levels.run(8)
            knuth = GeneralCostEnumerator(grammar, universe)
            knuth.run(8)
            for lhs in {rule.lhs for rule in grammar.get_all_rules()}:
                assert enumerated_costs(knuth, lhs) == enumerated_costs(levels, lhs)

    def test_real_valued_costs(self):
        rule_costs = {
            "and": 1.5,
            "or": 0.75,
            "not": 0.5,
            "x0": 1.0,
            "x1": 0.6,
            "x2": 1.3,
        }
        combine = additive_cost(lambda rule: rule_costs[rule.name])
        enumerator = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=combine
        )
        enumerator.run(4.0)
        # every rule costs at least 0.5, so every expression of cost at most 4 has at most 8 nodes
        expected = brute_force_costs_by_size(
            self.boolean_grammar, self.boolean_universe, 8, combine
        )
        self.assert_costs_match(enumerated_costs(enumerator, bool), expected[bool], 4.0)

    def test_depth(self):
        enumerator = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=depth_cost
        )
        enumerator.run(3)
        # every expression of depth at most 3 has at most 7 nodes
        expected = brute_force_costs_by_size(
            self.boolean_grammar, self.boolean_universe, 7, depth_cost
        )
        self.assert_costs_match(enumerated_costs(enumerator, bool), expected[bool], 3)

    def test_negative_log_probability(self):
        weights = {"and": 2, "or": 1, "not": 3, "x0": 4, "x1": 1, "x2": 1}
        grammar = Grammar(bool)
        for rule in self.boolean_grammar.get_all_rules():
            grammar.add_rule(
                Rule(rule.name, rule.lhs, rule.rhs, rule.func, weights[rule.name])
            )
        combine = additive_cost(negative_log_probability(grammar))
        enumerator = GeneralCostEnumerator(
            grammar, self.boolean_universe, combine=combine
        )
        enumerator.run(7.0)
        # every rule costs at least -log(4/12) > 1, so every expression of cost at most 7 has at most 6 nodes
        expected = brute_force_costs_by_size(grammar, self.boolean_universe, 6, combine)
        self.assert_costs_match(enumerated_costs(enumerator, bool), expected[bool], 7.0)
        # the minimal expression for each meaning is a most probable one
        for meaning, expression in enumerator.get_expressions().items():
            assert grammar.log_prior(expression) == pytest.approx(
                -enumerator.get_costs()[meaning]
            )

    def test_zero_costs(self):
        combine = additive_cost(lambda rule: 0 if rule.name == "not" else 1)
        enumerator = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=combine
        )
        enumerator.run(3)
        costs = {
            str(expression): enumerator.get_costs()[meaning]
            for meaning, expression in enumerator.get_expressions().items()
        }
        assert costs["not(x0)"] == 1

    def test_resume(self):
        combine = additive_cost(lambda rule: 0.75 if rule.name == "or" else 1.0)
        resumed = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=combine
        )
        for max_cost in (1.0, 2.5, 3.0, 4.75, 6.0):
            resumed.run(max_cost)
        fresh = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=combine
        )
        fresh.run(6.0)
        assert enumerated_costs(resumed, bool) == enumerated_costs(fresh, bool)

    def test_target(self):
        grammar = TestEnumeration.targeted_grammar()
        for combine, max_cost, steps in (
            (additive_cost(unit_cost), 8, (2, 5, 8)),
            (depth_cost, 4, (1, 3, 4)),
            (
                additive_cost(lambda rule: {"+": 0.5, ">": 0}.get(rule.name, 1)),
                4.5,
                (1.5, 4.5),
            ),
        ):
            full = GeneralCostEnumerator(
                grammar, self.numbers_universe, combine=combine, target=None
            )
            full.run(max_cost)
            targeted = GeneralCostEnumerator(
                grammar, self.numbers_universe, combine=combine, target=bool
            )
            for step in steps:
                targeted.run(step)
            assert enumerated_costs(targeted, bool) == enumerated_costs(full, bool)
            # only the ints which can be part of a bool costing at most `max_cost` are found
            found = enumerated_costs(targeted, int)
            assert len(found) < len(enumerated_costs(full, int))
            for value, cost in enumerated_costs(full, int).items():
                if targeted.context_bound(int, cost) <= max_cost:
                    assert found[value] == cost
            assert targeted.context_bound(str, 1) == math.inf
            assert not targeted.get_states(str)
        # an int of size c needs `>` and another int to become a bool, which then has size at least c + 2, and depth
        # at least one more than the int's
        sizes = GeneralCostEnumerator(grammar, self.numbers_universe, target=bool)
        assert sizes.context_bound(int, 3) == 5
        assert sizes.context_bound(bool, 3) == 3
        depths = GeneralCostEnumerator(
            grammar, self.numbers_universe, combine=depth_cost, target=bool
        )
        assert depths.context_bound(int, 3) == 4

    def test_target_max_meanings(self):
        # `max_meanings` counts meanings of the target by default, not of the start symbol (which, as an `int` target
        # does not need it, is never enumerated)
        enumerator = GeneralCostEnumerator(
            self.numbers_grammar, self.numbers_universe, target=int
        )
        enumerator.run(math.inf, max_meanings=5)
        assert len(enumerator.get_states(int)) == 5
        assert not enumerator.get_states(bool)

    def test_target_saturation(self):
        # an LHS which cannot be part of an expression of the target is skipped at every bound, so it neither prevents
        # saturation nor is enumerated by `run(math.inf)` (here, it has infinitely many meanings)
        grammar = Grammar(bool)
        for rule in self.boolean_grammar.get_all_rules():
            grammar.add_rule(rule)
        grammar.add_rule(Rule("s", str, None, lambda *args: "s"))
        grammar.add_rule(Rule("double", str, (str,), lambda text: text * 2))
        for enumerator_class in (AdditiveCostEnumerator, GeneralCostEnumerator):
            enumerator = enumerator_class(grammar, self.boolean_universe)
            enumerator.run(100)
            assert enumerator.is_saturated
            enumerator.run(math.inf)
            assert len(enumerator.get_states()) == 2**8
            assert not enumerator.get_states(str)

    def test_saturation(self):
        enumerator = GeneralCostEnumerator(self.boolean_grammar, self.boolean_universe)
        # a fresh enumerator has found nothing yet, so it cannot be saturated
        assert not enumerator.is_saturated
        enumerator.run(5)
        assert not enumerator.is_saturated
        enumerator.run(math.inf)
        assert enumerator.is_saturated
        # every Boolean function of three variables is expressible
        assert len(enumerator.get_states()) == 2**8

    def test_max_meanings(self):
        enumerator = GeneralCostEnumerator(self.boolean_grammar, self.boolean_universe)
        enumerator.run(math.inf, max_meanings=50)
        assert len(enumerator.get_states()) == 50
        enumerator.run(7)
        expected = brute_force_costs(self.boolean_grammar, self.boolean_universe, 7)
        assert enumerated_costs(enumerator, bool) == {
            value: cost for value, cost in expected[bool].items() if cost <= 7
        }

    def test_not_superior(self):
        # `not` is cheaper than its child, so this is not a superior function
        def combine(rule, child_costs):
            return 1 if rule.name == "not" else 1 + sum(child_costs)

        enumerator = GeneralCostEnumerator(
            self.boolean_grammar, self.boolean_universe, combine=combine
        )
        with pytest.raises(ValueError):
            enumerator.run(5)
