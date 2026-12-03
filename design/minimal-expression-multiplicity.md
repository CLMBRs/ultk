# Design: counting minimal expressions per meaning

Status: proposal (no code changes yet).

## 1. Motivation

`AdditiveCostEnumerator` and `GeneralCostEnumerator` find, for every meaning `m`, a *single* cheapest expression and its
cost `L(m)`. That is a minimum-description-length (Viterbi) view of the grammar. A Bayesian learner with the grammar as a
prior instead cares about the *marginal* probability of a meaning,

    P(m) = sum over expressions t with meaning m of p(t).

Writing `p*(m) = max_t p(t) = exp(-L(m))` when costs are negative log probabilities, the two are related exactly by

    ln P(m) = ln p*(m) + ln M(m),     M(m) = sum_t p(t) / p*(m) >= 1.

`M(m)` is the *multiplicity* of `m`. It is invisible in the current output, so analyses that rank meanings by minimal
length (e.g. "quantifiers satisfying semantic universals have shorter minimal description length") cannot tell whether
the ranking survives marginalizing over derivations.

The cheapest useful part of `M(m)` is the number of *minimal* expressions of `m`:

    g(m) = number of distinct expressions of cost L(m) with meaning m.

The enumerators already visit every (rule, minimal children) combination that reaches a meaning at its minimal cost, and
then discard the ties. Keeping them costs one integer per state.

### Why `g` matters (prototype evidence)

A throwaway prototype (not in this repo) used the Boolean grammar `F -> x_i | not F | F and F | F or F` with three
features over the 8 referents `{0,1}^3` (256 possible meanings), unit costs, and ordered syntactic terms counted
separately (so `x and y` and `y and x` are two terms).

- With a PCFG-style size penalty `z^size`, as the penalty gets strong the marginal `P(m)` approaches `g(m) z^L(m) / F(z)`
  (within 17% for all 256 meanings at `z = 0.02 rho`), and the ordering of meanings by `P` agrees with the lexicographic
  order `(L, -g)` (Spearman 0.992).
- Across penalties from strong to near-critical, `-ln P` correlates 0.988 or more with `L`: `L` alone is a good proxy in
  aggregate. At fixed `L`, though, `g` varies a lot (at `L = 12`, `g` ranges over 32 to 288), and the constants (`L = 4`)
  have `g = 6` each.
- Under uniform sampling of *very large* terms (a different object: conditioning on huge size), the two constant
  meanings hold about 26% of the mass despite `L = 4`, because contradictions and tautologies have enormous numbers of
  derivations.

References for the broader picture are in section 8.

## 2. Definitions and a rigorous bound

For an `LHS` and meaning `m`:

- `L(m)`: minimal cost (already computed).
- `g(m)`: number of distinct `GrammaticalExpression` trees of cost exactly `L(m)` with meaning `m`. "Distinct" means
  distinct as syntactic trees: rule names and ordered children. So for a commutative rule `and`, `and(a, b)` and
  `and(b, a)` are two expressions (when `a != b`), and two terminal rules with the same meaning count separately.
- Ground-state mass under a probabilistic grammar: `G(m) = g(m) * exp(-L(m))`, where costs are
  `negative_log_probability(grammar)`.

**Claim.** If the grammar's rule weights define a probability distribution over rules of each LHS (as
`Grammar.probability` assumes), then for every meaning `P(m) >= G(m)`, and `sum_m G(m) <= 1`.

*Proof.* Each of the `g(m)` minimal expressions is a distinct derivation tree with probability exactly `exp(-L(m))`, and
`P(m)` is the sum of probabilities of all derivation trees with meaning `m`; distinct meanings have disjoint sets of
trees. Hence `P(m) >= G(m)` and `sum_m G(m) <= sum_m P(m) <= 1`. (Equality of the last sum needs a consistent grammar.)

The deficit `1 - sum_m G(m)` is the probability mass of non-minimal derivations ("dark mass"); reporting it tells the user
how much the marginal prior can differ from the minimal-expression view.

## 3. Algorithm: a (min, +) semiring with counts

Equip pairs `(cost, count)` with
- addition: keep the smaller cost; if costs are equal, add counts;
- multiplication (rule application): add costs and rule cost, multiply counts.

This is the standard "number of shortest derivations" semiring; Knuth's generalization of Dijkstra computes it correctly
when every rule has positive cost. The key fact is that every minimal expression of `m` has *minimal* children
(otherwise replacing a child by a cheaper one with the same meaning would give a cheaper expression of `m`). So

    g(m) = sum over (rule r, child meanings m_1..m_k) with cost(r) + sum_i L(m_i) = L(m) and r(m_1..m_k) = m
           of  prod_i g(m_i).

The enumerators already enumerate exactly those tuples.

### 3.1 `AdditiveCostEnumerator`

`_expand_rule(rule, cost)` iterates `product(*pools)` over children that have exactly the split costs, and calls
`_add(rule, cost, children, meaning)`. Today `_add` returns `False` when `meaning in states`. With counting:

- compute `weight = prod(counts[child_lhs][child] for child ...)` (1 for a terminal);
- if the meaning is new: record the state and set `counts[lhs][meaning] = weight`;
- else if `states[lhs][meaning].cost == cost`: it is a tie at minimal cost, so `counts[lhs][meaning] += weight`;
- else (the meaning was found at a lower cost): discard.

Counts are kept in a separate dict `_counts: dict[LHS, dict[meaning, int]]` rather than in the frozen
`SemanticState`, so `SemanticState` and `get_states` stay unchanged and counts can be rolled back (see 5.1).
Python integers are exact, so no overflow.

### 3.2 `GeneralCostEnumerator`

Add `count: int` to `_Tentative`. In `_offer`: if the candidate's cost is lower than the tentative cost (or there is none),
set the count to the product of the children's counts; if equal, add it; if higher, discard. `_make_minimal` moves the
count into `_counts`. Combinations are offered exactly once (see `_combine_with`), and a combination is only offered when
all its children are minimal, so their counts are final.

Supported in a second step, because of the hazards in 5.2 and 5.3.

## 4. API

```python
class AdditiveCostEnumerator:
    def __init__(..., count_minimal: bool = False): ...
    def get_counts(self, lhs=None) -> dict[Meaning, int]:
        """Number of distinct minimal expressions of each meaning found so far."""

    def get_ground_state_masses(self, lhs=None) -> dict[Meaning, float]:
        """g(m) * exp(-cost(m)): a lower bound on the marginal prior of each meaning
        (valid when costs are `negative_log_probability(grammar)` of a consistent grammar)."""
```

`count_minimal` is off by default: counting adds one dictionary lookup per child per candidate in the inner loop, which
may matter with fast `MeaningRepresentation`s. `get_counts` raises if counting was not enabled. A convenience
`ground_state_mass_deficit()` returns `1 - sum(G)` for the target LHS (only meaningful once the cost bound is large
enough that most mass is accounted for; document this).

## 5. Hazards

### 5.1 Resuming after `max_meanings`

`AdditiveCostEnumerator.run` may stop partway through a level, and the comment there says "resuming will redo it, which is
correct because only new meanings are ever added". With counting, redoing a partially processed level would double count
every tie found before the stop. Fix: journal the `(lhs, meaning)` keys touched in the current priority batch and, on
early return, reset their counts to 0 so the redo rebuilds them. (`GeneralCostEnumerator` stops only between
`_make_minimal` calls, after a meaning's combinations are all offered, so it has no partial batch.) Needs a test: run with
`max_meanings`, resume, compare counts with a single uninterrupted run.

### 5.2 Float ties

`AdditiveCostEnumerator` converts costs to exact `Fraction`s, so ties are exact. `GeneralCostEnumerator` compares floats;
two derivations with the same multiset of rules but a different summation order could differ in the last bit and be
treated as different costs, silently undercounting. So: counting in v1 only for `AdditiveCostEnumerator` (this also works
with `negative_log_probability`, where "tie" then means identical exact weights, i.e. the same multiset of rule
probabilities), and for `GeneralCostEnumerator` only after deciding on a tie tolerance or exact arithmetic.

### 5.3 Zero-cost rules and cycles

With zero-cost rules (allowed by `GeneralCostEnumerator`), a cycle such as `X -> f(X)` of cost 0 gives infinitely many
minimal expressions, so `g` would be infinite. Detect and raise (or define `g` modulo the cycle). The additive enumerator
requires positive costs, so `g` is always finite there.

### 5.4 Targets and bounds

With a `target`, other LHSs are enumerated only up to `max_cost - context_cost`. Their counts are exact for the meanings
found, since all minimal tuples within the bound are visited, but meanings beyond the bound are absent. Document that
`ground_state_mass_deficit` depends on the bound.

### 5.5 Which expressions count

`g` counts syntactic trees, including orderings of commutative operators and associativity bracketings. These dominate
the multiplicity when there are many distinct leaves (a conjunction of `k` distinct leaves has `(2k-2)!/(k-1)!` ordered
binary expressions of the same cost). That is a property of the grammar, not a bug, but users may want a symmetry-reduced
count. Out of scope here; see 7.

## 6. Tests

Extend the existing `brute_force_costs` in `src/tests/test_enumeration.py` to also return counts: among all expressions
of minimal cost per value, count them. Then:

1. `g` from the enumerator equals the brute-force count, for the existing Boolean and multi-type test grammars and the
   weighted grammar, over a range of `max_cost`.
2. Resume test with `max_meanings` (section 5.1).
3. Target test: counts agree with `target=None` for the meanings both find.
4. Bound test: for a consistent probabilistic grammar, `sum(G) <= 1`, and for every meaning `G(m) <= P(m)` where `P(m)`
   is computed by summing `Grammar.prior` over brute-forced expressions up to a large cost.
5. Prototype reference values for the Boolean grammar above (3 features, unit costs, ordered terms): meanings first
   appearing at cost `n = 1..10` number 3, 3, 6, 20, 8, 44, 12, 24, 7, 64; `g` is 1 for `x_i` and `not x_i`, 2 for
   `x_i and x_j` and `x_i or x_j`, and 6 for each of the two constants at cost 4. The brute-force comparison above makes
   hard-coding these unnecessary, but they are good sanity values.

## 7. Non-goals and follow-ups

- **Full counting (excited states).** Counting all derivations of cost `c > L(m)` needs per-cost supports of
  non-minimal meanings, so the candidate set is no longer just minimal representatives. It gives exact size-graded priors
  `P_n(m)` but costs more; separate design.
- **Boltzmann sampling** of terms from the grammar (with size tuned by a parameter and rejection to a target size) to
  estimate `P(m)` and aggregate properties for large universes where meanings cannot be enumerated.
- **Symmetry-reduced counts** (flattened/unordered n-ary terms) to remove commutativity/associativity artifacts.
- **Reporting** in `Grammar.get_minimal_expressions` and the quantifier-learning example: add `count`, `ground_state_mass`.

## 8. References

- D. Knuth (1977), A generalization of Dijkstra's algorithm. M.-J. Nederhof (2003), Weighted deductive parsing and
  Knuth's algorithm (Computational Linguistics 29(1)). J. Goodman (1999), Semiring parsing (from memory).
- van de Pol, Lodder, van Maanen, Steinert-Threlkeld, Szymanik (2023), Quantifiers satisfying semantic universals have
  shorter minimal description length (Cognition 232).
- Boolean formulas and probability vs complexity: Lefmann and Savicky; Kozik (2008), Subcritical pattern languages for
  and/or trees (DMTCS proc. AI); Genitrini, Gittenberger, Kraus, Mailler (2013), Associative and commutative tree
  representations for Boolean functions.
- Viterbi vs marginal: K. Sima'an (1996), Computational complexity of probabilistic disambiguation by means of
  tree-grammars (COLING).
- Algorithmic probability: Levin's coding theorem, `K(x) = -log m(x) + O(1)`; Li and Vitanyi, *An Introduction to
  Kolmogorov Complexity and Its Applications*, section 4.3; Dingle, Camargo, Louis (2018), Input-output maps are
  strongly biased towards simple outputs (Nature Communications 9:761), for non-universal maps; Soler-Toscano, Zenil,
  Delahaye, Gauvrit (2014), Calculating Kolmogorov complexity from the output frequency distributions of small Turing
  machines (PLoS ONE 9(5)).
