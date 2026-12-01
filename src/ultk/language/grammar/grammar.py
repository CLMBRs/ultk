import inspect
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from itertools import product
from typing import Any, Callable, Generator, TypedDict, TypeVar
from yaml import load
from functools import cache
from math import log

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader

from ultk.language.language import Expression
from ultk.language.semantics import Meaning, Referent, Universe
from ultk.util.frozendict import FrozenDict

T = TypeVar("T")


def _is_terminal_type(annotation: Any, terminal_types: tuple[Any, ...]) -> bool:
    """Whether a type annotation is one of `terminal_types`, or a subclass of one.

    Protocols are only matched exactly, because `issubclass` cannot be used with most protocols.
    """
    for terminal_type in terminal_types:
        if annotation is terminal_type:
            return True
        if (
            inspect.isclass(annotation)
            and inspect.isclass(terminal_type)
            and not getattr(terminal_type, "_is_protocol", False)
            and issubclass(annotation, terminal_type)
        ):
            return True
    return False


def _constant_terminal(func: Callable[[], Any]) -> Callable[[Any], Any]:
    """Turn a function of no arguments into the function of a terminal rule, which takes the referent and ignores it."""

    def terminal(referent: Any) -> Any:
        return func()

    terminal.__name__ = func.__name__
    terminal.__doc__ = func.__doc__
    return terminal


@dataclass(frozen=True)
class Rule:
    """Basic class for a grammar rule.  Grammar rules in ULTK correspond
    to functions.  One can think of a grammar as generating complex functions from
    more basic ones.

    Attributes:
        lhs: left-hand side of the rule (can be anything)
            conceptually, the output type of a function
        rhs: right-hand side; assumed to be an iterable
            conceptually, a list of types of inputs
        func: a callable, the function to be computed when a node with this rule is executed
        name: name of the function
        weight: a relative weight to assign to this rule
            when added to a grammar, all rules with the same LHS will be weighted together
    """

    name: str
    lhs: Any
    rhs: Sequence | None
    func: Callable = lambda *args: None
    weight: float = 1.0

    def is_terminal(self) -> bool:
        """Whether this is a terminal rule.  In our framework, this means that RHS is empty,
        i.e. there are no arguments to the function.
        """
        return self.rhs is None

    def __str__(self) -> str:
        out_str = f"{str(self.lhs)} -> {self.name}"
        if self.rhs is not None:
            out_str += f"({', '.join(str(typ) for typ in self.rhs)})"
        return out_str

    @classmethod
    def from_callable(
        cls, func: Callable, terminal_types: tuple[Any, ...] = (Referent,)
    ) -> "Rule":
        """Create a Rule from the type-annotations of a function.

        For example, given the following method definition:
        ```python
        def _and(p1: bool, p2: bool) -> bool:
            return p1 and p2
        ```

        This class method will return the Rule:
        ```
        Rule(name="_and", lhs=bool, rhs=(bool, bool), func=_and)
        ```

        There are two special kwargs that can be used in the function definition:
        - `weight`: a float, which will be used as the weight of the rule
        - `name`: a string, which will be used as the name of the rule, if you want it to be different than the name of the method

        A function whose only argument is annotated with one of `terminal_types` (or a subclass of one) becomes a
        terminal rule (with `rhs=None`): when an expression is evaluated, its function is applied to the referent.  By
        default, these are functions of a `Referent`.  A grammar whose terminals take something else (e.g. a protocol
        that referents implement) can pass its own `terminal_types`.

        A function with no arguments (other than `weight` and `name`), such as `def one() -> int: return 1`, is a
        constant: it also becomes a terminal rule, whose `func` takes the referent and ignores it.

        Args:
            func: a type-annotated function
            terminal_types: the argument types which make a function of one argument a terminal rule

        Returns:
            the Rule
        """
        annotations = inspect.signature(func)
        if annotations.return_annotation is inspect.Signature.empty:
            raise ValueError(
                f"Function {func} must have a return annotation to be used as a Rule."
            )
        # dict so that deletion is possible
        weight: float = 1.0
        args = dict(annotations.parameters)
        if "weight" in args:
            # assign weight as the default value of weight kwarg
            weight = float(args["weight"].default)
            # delete because weight is a special term, not part of RHS like other params
            del args["weight"]
        # allow custon names too
        rule_name = func.__name__
        if "name" in args and args["name"].default is not inspect._empty:
            rule_name = args["name"].default
            del args["name"]
        # parameters = {'name': Parameter} ordereddict, so we want the values
        # each value is a Paramter, with .annotation being the actual annotation
        rhs: tuple[Any, ...] | None = tuple(arg.annotation for arg in args.values())
        # a function of one argument, annotated with a terminal type, is a terminal: no children = None RHS
        if rhs and len(rhs) == 1 and _is_terminal_type(rhs[0], terminal_types):
            rhs = None
        # a function of no arguments is a constant, i.e. a terminal which does not depend on the referent
        rule_func = func
        if rhs == ():
            rhs = None
            rule_func = _constant_terminal(func)
        return cls(
            name=rule_name,
            lhs=annotations.return_annotation,
            rhs=rhs,
            func=rule_func,
            weight=weight,
        )


# We need to use unsafe hash here, because the class needs to be both mutable and hashable (e.g., see https://github.com/CLMBRs/ultk/blob/main/src/ultk/effcomm/agent.py#L30).
@dataclass(eq=True, kw_only=True, unsafe_hash=True)
class GrammaticalExpression(Expression[T]):
    """A GrammaticalExpression has been built up from a Grammar by applying a sequence of Rules.
    Crucially, it is _callable_, using the functions corresponding to each rule.

    A GrammaticalExpression, when called, takes in a Referent.  Because of this, a Meaning can
    be generated by specifying a Universe (which contains Referents).

    Attributes:
        rule_name: name of the top-most function
        func: the function
        children: child expressions (possibly empty)
    """

    rule_name: str
    func: Callable
    children: tuple | None
    term_expression: str = ""

    def __post_init__(self):
        if not self.term_expression:
            self.term_expression = str(self)

    def yield_string(self) -> str:
        """Get the 'yield' string of this term, i.e. the concatenation
        of the leaf nodes.

        This is useful for thinking of a `Grammar` as generating derivation trees for
        an underlying CFG.  This method will then generate the strings generated by
        the corresponding CFG.
        """
        if self.children is None:
            return str(self)
        return "".join(child.yield_string() for child in self.children)

    def evaluate(self, universe: Universe) -> Meaning:
        """Get the meaning of this expression over a universe.

        The meaning is computed compositionally: the meaning of a terminal maps each referent to the value
        of its function at that referent, and the meaning of any other expression applies its function,
        referent-by-referent, to the meanings of its children (see `Meaning.apply`).  The meaning of every
        sub-expression is stored in its `meaning` attribute, and reused by later calls with the same universe.

        Args:
            universe: the universe over which to evaluate this expression

        Returns:
            the meaning of this expression
        """
        # NB: important to use `not self.meaning` and not `self.meaning is None` because of how
        # Expression.__init__ initializes an "empty" meaning if `None` is passed
        if self.meaning and (
            self.meaning.universe is universe or self.meaning.universe == universe
        ):
            return self.meaning
        if self.children is None:
            self.meaning = Meaning.from_function(self.func, universe)
        elif self.children:
            self.meaning = Meaning.apply(
                self.func, *(child.evaluate(universe) for child in self.children)
            )
        else:
            # a function of no arguments
            self.meaning = Meaning(
                tuple(self.func() for _ in universe.referents), universe
            )
        return self.meaning

    def add_child(self, child) -> None:
        if self.children is None:
            self.children = tuple([child])
        else:
            self.children = self.children + (child,)

    def complement(self) -> Meaning:
        """Get the complement of the meaning of this expression, i.e. the set of all referents for which
        the expression evaluates to False."""

        return Meaning(
            tuple(not val for val in self.meaning.mapping),
            self.meaning.universe,
        )

    def draw_referent(self, complement=False):
        """Get a random referent from the meaning's referents."""
        universe_refs = self.meaning.universe.referents
        if complement:
            return random.choice(
                [r for r, v in zip(universe_refs, self.meaning.mapping) if not v]
            )
        return random.choice(
            [r for r, v in zip(universe_refs, self.meaning.mapping) if v]
        )

    def to_dict(self) -> dict:
        the_dict = super().to_dict()
        the_dict["term_expression"] = self.term_expression
        the_dict["rule_name"] = self.rule_name
        the_dict["length"] = len(self)
        if self.children:
            the_dict["children"] = tuple(child.to_dict() for child in self.children)
        return the_dict

    # Following function counts the total number of atoms / leaf nodes, as opposed to __len__, which counts all nodes
    def count_atoms(self):
        if self.children is None:
            return 1
        return sum(child.count_atoms() for child in self.children)

    def replace_children(self, children) -> None:
        self.children = children

    @cache
    def node_count(self) -> int:
        """Count the node of a GrammaticalExpression

        Returns:
            int: node count
        """
        counter = 1
        stack = [self]
        while stack:
            current_node = stack.pop()
            children = current_node.children if current_node.children else ()
            for child in children:
                stack.append(child)
                counter += 1
        return counter

    @classmethod
    def from_dict(cls, the_dict: dict, grammar: "Grammar") -> "GrammaticalExpression":
        children = the_dict.get("children")
        if children:
            children = tuple(cls.from_dict(child, grammar) for child in children)
        return cls(
            rule_name=the_dict["rule_name"],
            func=grammar._rules_by_name[the_dict["rule_name"]].func,
            children=children,
            term_expression=the_dict["term_expression"],
            meaning=the_dict["meaning"],
        )

    def __call__(self, *args):
        if self.children is None:
            return self.func(*args)
        return self.func(*(child(*args) for child in self.children))

    def __len__(self):
        length = 1
        if self.children is not None:
            length += sum(len(child) for child in self.children)
        return length

    def __lt__(self, other) -> bool:
        if not isinstance(other, GrammaticalExpression):
            raise TypeError(f"Cannot compare GrammaticalExpression with {type(other)}.")
        children = self.children or tuple([])
        other_children = other.children or tuple([])
        return (self.rule_name, self.form, self.func, children) < (
            other.rule_name,
            other.form,
            other.func,
            other_children,
        )

    def __str__(self):
        out_str = self.rule_name
        if self.children is not None:
            out_str += f"({', '.join(str(child) for child in self.children)})"
        return out_str

    def __repr__(self):
        return f"GrammaticalExpression({self.form}, {self.rule_name}, {self.children}, {self.term_expression}, {self.meaning})"


class UniquenessArgs(TypedDict):
    """Arguments for specifying uniqueness of GrammaticalExpressions in a Grammar.

    Attributes:
        unique_expressions: a dictionary in which to store unique Expressions
        key: a function used to evaluate uniqueness
        compare_func: a comparison function, used to decide which Expression to add to the dict
            new Expressions will be added as values to `unique_dict` only if they are minimal
            among those sharing the same key (by `unique_key`) according to this func
    """

    unique_expressions: dict[Any, dict[Any, GrammaticalExpression]]
    key: Callable[[GrammaticalExpression], Any]
    compare_func: Callable[[GrammaticalExpression, GrammaticalExpression], bool]


class Grammar:
    """At its core, a Grammar is a set of Rules with methods for generating GrammaticalExpressions."""

    def __init__(self, start: Any):
        # _rules: nonterminals -> list of rules
        self._rules: dict[Any, list[Rule]] = defaultdict(list)
        # name -> rule, for fast lookup in parsing
        self._rules_by_name: dict[str, Rule] = {}
        self._start = start

    def __iter__(self):
        # Return an iterator object
        return iter(self._rules_by_name.items())

    def __next__(self):
        # Return the next rule in the iterator
        # Raise StopIteration if there are no more rules
        raise StopIteration

    def __or__(self, other: "Grammar") -> "Grammar":
        # Combine two grammars into one, with the same start symbol.
        if self._start != other._start:
            raise ValueError("Grammars must have the same start symbol to be combined.")
        new_grammar = Grammar(self._start)
        for rule in self.get_all_rules() + other.get_all_rules():
            new_grammar.add_rule(rule)
        return new_grammar

    def add_rule(self, rule: Rule):
        self._rules[rule.lhs].append(rule)
        if rule.name in self._rules_by_name:
            raise ValueError(
                f"Rules of a grammar must have unique names. This grammar already has a rule named {rule.name}."
            )
        self._rules_by_name[rule.name] = rule

    # @cache, unhashable, or embed it as a property (change every time Grammar is changed)
    def probability(self, rule: Rule) -> float:
        return float(rule.weight) / sum([r.weight for r in self._rules[rule.lhs]])

    # @cache, unhashable, or embed it as a property (change every time Grammar is changed)
    def log_probability(self, rule: Rule) -> float:
        return log(float(rule.weight)) - log(
            sum([r.weight for r in self._rules[rule.lhs]])
        )

    def prior(self, expr: GrammaticalExpression) -> float:
        """Prior of a GrammaticalExpression

        Args:
            expr (GrammaticalExpression): the GrammaticalExpression for compuation

        Returns:
            float: prior
        """
        probability = self.probability(self._rules_by_name[expr.rule_name])
        children = expr.children if expr.children else ()
        for child in children:
            probability = probability * (self.prior(child))
        return probability

    def log_prior(self, expr: GrammaticalExpression) -> float:
        """Prior of a GrammaticalExpression in log probability

        Args:
            expr (GrammaticalExpression): the GrammaticalExpression for compuation

        Returns:
            float: log prior
        """
        probability = self.log_probability(self._rules_by_name[expr.rule_name])
        children = expr.children if expr.children else ()
        for child in children:
            probability = probability + (self.log_prior(child))
        return probability

    def parse(
        self,
        expression: str,
        opener: str = "(",
        closer: str = ")",
        delimiter: str = ",",
    ) -> GrammaticalExpression:
        """Parse a string representation of an expression of a grammar.
        Note that this is not a general-purpose parsing algorithm.  We assume that the strings are of the form
            parent_name(child1_name, ..., childn_name)
        where parent_name is the name of a rule of this grammar that has a length-n RHS, and that
        childi_name is the name of a rule for each child i.

        Args:
            expression: string in the above format

        Returns:
            the corresponding GrammaticalExpression
        """
        # see nltk.tree.Tree.fromstring for inspiration
        # tokenize string roughly by splitting at open brackets, close brackets, and delimiters
        open_re, close_re, delimit_re = (
            re.escape(opener),
            re.escape(closer),
            re.escape(delimiter),
        )
        name_pattern = f"[^{open_re}{close_re}{delimit_re}]+"
        token_regex = re.compile(
            rf"{name_pattern}{open_re}|{name_pattern}|{delimit_re}\s*|{close_re}"
        )

        # stack to store the tree being built
        stack: list[GrammaticalExpression] = []

        for match in token_regex.finditer(expression):
            # strip trailing whitespace if needed
            token = match.group().strip()
            # start a new expression
            if token[-1] == opener:
                name = token[:-1]
                stack.append(
                    GrammaticalExpression(
                        rule_name=name,
                        func=self._rules_by_name[name].func,
                        children=tuple(),
                    )
                )
            # finish an expression
            elif token == delimiter or token == closer:
                # finished a child expression
                # TODO: are there edge cases that distinguish delimiter from closer?
                child = stack.pop()
                stack[-1].add_child(child)
            else:
                # primitive, no children, just look up
                stack.append(
                    GrammaticalExpression(
                        rule_name=token,
                        func=self._rules_by_name[token].func,
                        children=None,
                    )
                )
        if len(stack) != 1:
            raise ValueError(f"Could not parse string {expression}")
        return stack[0]

    def generate(self, lhs: Any = None, max_depth=3, depth=0) -> GrammaticalExpression:
        """Generate an expression from a given lhs."""
        if lhs is None:
            lhs = self._start
        rules = self._rules[lhs]
        # Stop there from being a high chance of infinite recusion
        if depth > max_depth:
            filtered_rules = list(filter(lambda rule: rule.rhs is None, rules))
            if len(filtered_rules) != 0:
                rules = filtered_rules
        the_rule = random.choices(rules, weights=[rule.weight for rule in rules], k=1)[
            0
        ]
        children = (
            None
            if the_rule.rhs is None
            else tuple(
                self.generate(child_lhs, max_depth=max_depth, depth=depth + 1)
                for child_lhs in the_rule.rhs
            )
        )
        # if the rule is terminal, rhs will be empty, so no recursive calls to generate will be made in this comprehension
        return GrammaticalExpression(
            rule_name=the_rule.name, func=the_rule.func, children=children
        )

    def enumerate(
        self,
        depth: int = 8,
        lhs: Any = None,
        uniqueness_args: UniquenessArgs | None = None,
    ) -> Generator[GrammaticalExpression, None, None]:
        """Enumerate all expressions from the grammar up to a given depth from a given LHS.
        This method also can update a specified dictionary to store only _unique_ expressions, with
        a user-specified criterion of uniqueness.

        Args:
            depth: how deep the trees should be
            lhs: left hand side to start from; defaults to the grammar's start symbol
            uniqueness_args: a dictionary specifying the parameters for uniqueness:
                unique_dict: a dictionary in which to store unique Expressions
                key: a function used to evaluate uniqueness
                compare_func: a comparison function, used to decide which Expression to add to the dict
                    new Expressions will be added as values to `unique_dict` only if they are _minimal_
                    among those sharing the same key (by `unique_key`) according to this func

        Yields:
            all GrammaticalExpressions up to depth
        """
        if lhs is None:
            lhs = self._start
        cache: defaultdict = defaultdict(list)
        for num in range(depth):
            yield from self.enumerate_at_depth(num, lhs, uniqueness_args, cache)

    def enumerate_at_depth(
        self,
        depth: int,
        lhs: Any,
        uniqueness_args: UniquenessArgs | None = None,
        cache: dict | None = None,
    ) -> Generator[GrammaticalExpression, None, None]:
        """Enumerate GrammaticalExpressions for this Grammar _at_ a fixed depth."""

        if cache is None:
            cache = defaultdict(list)

        # enumerate from cache if we've seen these args before
        args_tuple = (depth, lhs)
        if args_tuple in cache:
            yield from cache[args_tuple]
        else:
            do_unique = uniqueness_args is not None
            if do_unique:
                unique_dict = uniqueness_args["unique_expressions"]
                key = uniqueness_args["key"]

                def add_unique(expression: GrammaticalExpression) -> bool:
                    """Add an expression to the unique_dict, if it is unique and shortest by the compare_func.
                    Return the outcome boolean."""
                    expr_key = key(expression)
                    # if the current expression has not been generated yet
                    # OR it is "less than" the current entry, add this one
                    if expr_key not in unique_dict[lhs] or uniqueness_args[
                        "compare_func"
                    ](expression, unique_dict[lhs][expr_key]):
                        unique_dict[lhs][expr_key] = expression
                        return True
                    return False

            # keep a meaning -> expr dict but also depth -> expr dict
            if depth == 0:
                for rule in self._rules[lhs]:
                    if rule.is_terminal():
                        cur_expr: GrammaticalExpression = GrammaticalExpression(
                            rule_name=rule.name, func=rule.func, children=None
                        )
                        if not do_unique or add_unique(cur_expr):
                            cache[args_tuple].append(cur_expr)
                            yield cur_expr
            else:
                for rule in self._rules[lhs]:
                    # can't use terminal rules when depth > 0
                    if rule.rhs is None:
                        continue

                    # get lists of possible depths for each child
                    for child_depths in product(range(depth), repeat=len(rule.rhs)):
                        if max(child_depths) < depth - 1:
                            continue
                        # get all possible children of the relevant depths
                        # unique by depth?!?!
                        children_iter = product(
                            *[
                                self.enumerate_at_depth(
                                    child_depth, child_lhs, uniqueness_args, cache
                                )
                                for child_depth, child_lhs in zip(
                                    child_depths, rule.rhs
                                )
                            ]
                        )
                        for children in children_iter:
                            cur_expr = GrammaticalExpression(
                                rule_name=rule.name, func=rule.func, children=children
                            )
                            if not do_unique or add_unique(cur_expr):
                                cache[args_tuple].append(cur_expr)
                                yield cur_expr

    def get_unique_expressions(
        self,
        depth: int,
        unique_key: Callable[[GrammaticalExpression], Any],
        compare_func: Callable[[GrammaticalExpression, GrammaticalExpression], bool],
        lhs: Any = None,
        max_size: float = float("inf"),
    ) -> dict[Any, GrammaticalExpression]:
        """Get all unique GrammaticalExpressions, up to a certain depth, with a user-specified criterion
        of uniqueness, and a specified comparison function for determining which Expression to save when there's a clash.
        This can be used, for instance, to measure the minimum description length of some
        Meanings, by using expression.evaluate(), which produces a Meaning for an Expression, as the
        key for determining uniqueness, and length of the expression as comparison.

        This is a wrapper around `enumerate`, but which produces the dictionary of key->Expression entries
        and returns it.  (`enumerate` is a generator with side effects).

        For Args, see the docstring for `enumerate`.

        Note: if you additionally want to store _all_ expressions, and not just the unique ones, you should
        directly use `enumerate`.

        Returns:
            dictionary of {key: GrammaticalExpression}, where the keys are generated by `unique_key`
            The GrammticalExpression which is the value will be the one that is minimum among
            `compare_func` amongst all Expressions up to `depth` which share the same key
        """
        unique_dict: dict[Any, dict[Any, GrammaticalExpression]] = defaultdict(dict)
        uniqueness_args: UniquenessArgs = {
            "unique_expressions": unique_dict,
            "key": unique_key,
            "compare_func": compare_func,
        }
        if lhs is None:
            lhs = self._start
        # run through generator, each iteration will update unique_dict
        for _ in self.enumerate(
            depth,
            lhs=lhs,
            uniqueness_args=uniqueness_args,
        ):
            if len(unique_dict) == max_size:
                break
            pass
        return unique_dict[lhs]

    def get_minimal_expressions(
        self,
        universe: Universe,
        max_cost: int,
        lhs: Any = None,
        cost: Callable[[Rule], float] | None = None,
        max_meanings: int | None = None,
        representation: Any = None,
        ignore_errors: bool = False,
    ) -> dict[Meaning, GrammaticalExpression]:
        """Get a minimal-cost expression for every meaning expressible with cost at most `max_cost`.

        Unlike `get_unique_expressions`, which enumerates expressions by depth and compares them with
        an arbitrary `compare_func`, this method enumerates _meanings_, in order of increasing cost, and builds
        larger expressions only from the cheapest representative of each meaning.  The result is
        exact: every meaning with an expression of cost at most `max_cost` is found, together with an
        expression of minimal cost.  With the default cost (1 per rule), the cost of an expression is its
        length (`len`), so this is the analog of calling `get_unique_expressions` with
        `unique_key=lambda expr: expr.evaluate(universe)` and `compare_func=lambda e1, e2: len(e1) < len(e2)`.

        This is a wrapper around `ultk.language.grammar.enumeration.AdditiveCostEnumerator`, with `lhs` as its
        target, so that meanings of other LHSs are only found as far as they can be part of an expression of `lhs`
        costing at most `max_cost`; see that class for more details, including how to continue an enumeration to a
        higher cost.

        Args:
            universe: the universe over which to evaluate expressions
            max_cost: the maximum cost of expressions to consider
            lhs: left hand side to start from; defaults to the grammar's start symbol
            cost: a function assigning a positive cost to each rule; defaults to 1 for every rule
            max_meanings: stop once this many meanings of `lhs` have been found
            representation: a `ultk.language.grammar.enumeration.MeaningRepresentation`, for representing
                meanings more efficiently during enumeration; by default, `Meaning`s are used
            ignore_errors: if True, skip expressions whose evaluation raises an Exception

        Returns:
            dictionary of {Meaning: GrammaticalExpression}, in order of increasing cost, where each
            expression has minimal cost among all expressions of `lhs` with its meaning
        """
        # imported here to avoid a circular import
        from ultk.language.grammar.enumeration import AdditiveCostEnumerator, unit_cost

        if lhs is None:
            lhs = self._start
        enumerator = AdditiveCostEnumerator(
            self,
            universe,
            cost=cost or unit_cost,
            representation=representation,
            ignore_errors=ignore_errors,
            target=lhs,
        )
        enumerator.run(max_cost, lhs=lhs, max_meanings=max_meanings)
        return enumerator.get_expressions(lhs)

    def get_all_rules(self) -> list[Rule]:
        """Get all rules as a list."""
        rules = []
        for lhs in self._rules:
            rules.extend(self._rules[lhs])
        return rules

    def __str__(self):
        return "Rules:\n" + "\n".join(f"\t{rule}" for rule in self.get_all_rules())

    @classmethod
    def from_yaml(cls, filename: str):
        """Read a grammar specified in a simple YAML format.

        Expected format:

        ```
        start: bool
        rules:
        - lhs: bool
          rhs:
          - bool
          - bool
          name: "and"
          func: "lambda p1, p2 : p1 and p2"
        - lhs: bool
          rhs:
          - bool
          - bool
          name: "or"
          func: "lambda p1, p2 : p1 or p2"
        ```

        Note that for each fule, the value for `func` will be passed to
        `eval`, so be careful!

        Arguments:
            filename: file containing a grammar in the above format
        """
        with open(filename, "r") as f:
            grammar_dict = load(f, Loader=Loader)
        grammar = cls(grammar_dict["start"])
        for rule_dict in grammar_dict["rules"]:
            if "func" in rule_dict:
                # TODO: look-up functions from a registry as well?
                rule_dict["func"] = eval(rule_dict["func"])
            if "weight" in rule_dict:
                rule_dict["weight"] = float(rule_dict["weight"])
            grammar.add_rule(Rule(**rule_dict))
        return grammar

    @classmethod
    def from_module(
        cls, module_name: str, terminal_types: tuple[Any, ...] = (Referent,)
    ) -> "Grammar":
        """Read a grammar from a module.

        The module should have a list of type-annotated method definitions, each of which will correspond to one Rule in the new Grammar.
        See the docstring for `Rule.from_callable` for more information on how that step works.

        The function will normally attempt to convert all functions (including imported functions) into Rules. However, if a tuple of
        functions called `grammar_rules` is defined in the module, it will only try to convert the functions contained in the tuple.

        The start symbol of the grammar can either be specified by `start = XXX` somewhere in the module,
        or will default to the LHS of the first rule in the module (aka the return type annotation of the first method definition).

        Arguments:
            module_name: name of the module
            terminal_types: the argument types which make a function of one argument a terminal rule (see
                `Rule.from_callable`)
        """
        module = import_module(module_name)
        grammar = cls(None)
        if hasattr(module, "grammar_rules") and type(module.grammar_rules) == tuple:
            possible_rules = module.grammar_rules
        else:
            possible_rules = tuple(value for _, value in inspect.getmembers(module))
        for value in possible_rules:
            # functions become rules
            if inspect.isfunction(value):
                grammar.add_rule(Rule.from_callable(value, terminal_types))
        # set start symbol if module specifies it
        if hasattr(module, "start") and module.start in grammar._rules:
            grammar._start = module.start
        # otherwise, LHS of the first rule in the module
        else:
            first_rule_name = next(iter(grammar._rules_by_name))
            grammar._start = grammar._rules_by_name[first_rule_name].lhs
        return grammar
