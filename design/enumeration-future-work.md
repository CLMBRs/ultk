# Enumeration: future work and design notes

Notes on ideas for `ultk.language.grammar.enumeration` that were discussed but deliberately left for later, with the
measurements and reasoning behind them.  Measurements are from a cloud container with 4 vCPUs (reported as Intel Xeon @
2.10 GHz), 15 GB of memory, Python 3.13.18 and numpy 2.3.5, at commit `eef8fe8` (after the target pruning of PR #78),
unless stated otherwise.  Absolute times vary between machines; ratios are more stable.

## Contents

- [Status](#status)
- [Deferred: deprecating `Grammar.get_unique_expressions`](#deferred-deprecating-grammarget_unique_expressions)
- [`unique_key` and `compare_func`: what the enumerators could support](#unique_key-and-compare_func-what-the-enumerators-could-support)
- [Batched evaluation in Python](#batched-evaluation-in-python)
- [Smaller values for large universes](#smaller-values-for-large-universes)
- [Running on a big-memory node](#running-on-a-big-memory-node)
- [A Rust (or Mojo) implementation](#a-rust-or-mojo-implementation)

## Status

`AdditiveCostEnumerator` and `GeneralCostEnumerator` find one minimal expression per meaning, in order of cost, and by
default only enumerate other LHSs as far as the grammar's start symbol (the `target`) needs them.  For C-RASP, this
reaches programs of size 19 over all strings up to length 12, and size 13 over all strings up to length 20 (see
`src/examples/crasp/BENCHMARKS.md`).  **We are not currently bottlenecked**, so everything below is optional.

## Deferred: deprecating `Grammar.get_unique_expressions`

Undecided; to revisit.  Findings so far:

- **Same meanings, different expressions.**  `get_unique_expressions(depth, key=evaluate, compare=len)` keeps, for each
  meaning, the shortest expression it found within a depth bound (`depth=d` means `depth_cost <= d`).
  `GeneralCostEnumerator(grammar, universe, combine=depth_cost).run(d)` finds exactly the same meanings (checked on the
  `learn_quant` grammar, 64 and 256 referents, depths 3 to 5), but keeps a minimal-*depth* expression for each, which
  is not always the shortest: at depth 5 over 256 referents, 1,166 of 6,158 expressions were longer (3,279 nodes in
  total).  Neither enumerator computes "shortest within a depth bound".
- **Speed.**  With the default target, `GeneralCostEnumerator` with depth costs is now faster than
  `get_unique_expressions` on that grammar (2.4 s versus 3 to 4 s at depth 5); without a target it was 10.8 s.
- **A thin wrapper would change results silently**, since a wrapper cannot tell whether `unique_key` and `compare_func`
  mean "meaning" and "length".  So the options are a `DeprecationWarning` on the existing implementation (pointing to
  `get_minimal_expressions`, and to `GeneralCostEnumerator` with `depth_cost`), or keeping it.
- **Callers**: `src/examples/learn_quant/scripts/generate_expressions.py`, and tests in `test_grammar.py` and
  `test_enumeration.py`.  Moving `learn_quant` to the enumerators would change its expressions, so needs its owners'
  agreement.  External callers are unknown.
- Already fixed: `max_size` compared the number of LHSs rather than of expressions, so it never applied; and the
  unused `Grammar.__next__` was removed.
- If it is deprecated, `enumerate`'s `uniqueness_args`, `enumerate_at_depth`'s uniqueness logic and `UniquenessArgs`
  would go with it; plain `enumerate` (every expression, not one per meaning) does something the enumerators do not.

## `unique_key` and `compare_func`: what the enumerators could support

Choosing expressions by one measure (`compare_func`) within a bound on another (depth) is legitimate: it is a
constrained optimization problem.  But `get_unique_expressions` only gives correct answers under unstated conditions,
because it keeps one representative per key and builds larger expressions only from those:

1. **`unique_key` must be compositional**: children with equal keys must give parents with equal keys (`evaluate` is;
   e.g. "is this meaning monotone?" is not).
2. **`compare_func` must survive substitution**: replacing a child by a better one with the same key must never make
   the parent worse (length does).  Counterexample: with rules `one`, `two` and `plus`, and "fewest distinct rules" as
   `compare_func`, it returns `plus(one, two)` (3 distinct rules) for 3, although `plus(plus(one, one), one)` has 2 and
   is within the depth bound.
3. **`compare_func` must be a consistent ordering** (a strict weak order); otherwise results depend on the order in
   which expressions are found.

Also, when the bound and the choice use different measures, the chosen expression depends on the bound (a deeper
bound can reveal a shorter expression); choosing by cost gives an answer that does not.

What the enumerators could support:

- **Keys.**  Compositional keys are already supported: a `MeaningRepresentation` *is* a compositional key.  For any
  function of the meaning, a small helper could group results afterwards: the cheapest expression of a group is the
  cheapest of its meanings' minimal expressions.  This is exact.
- **Orderings that survive substitution** can be expressed as costs.  A cheap extension would be tuple-valued costs in
  `GeneralCostEnumerator`, compared lexicographically: `(size, depth)` ("shortest, ties broken by shallowest") satisfies
  Knuth's conditions, but `(depth, size)` does not (a shallower child can make the parent longer).
- **Constrained problems** ("shortest within a depth bound") need a set of non-dominated (depth, size) pairs per
  meaning, or equivalently making the depth part of each LHS, which multiplies the work.  Only worth it if a use case
  (e.g. `learn_quant`) needs exactly those expressions.
- **Arbitrary `compare_func`** cannot be supported exactly by any method (including `get_unique_expressions`).

## Batched evaluation in Python

Most of the time per candidate is the fixed cost of numpy calls and Python objects, not the computation (see the
measurements [below](#measurements)).  Evaluating candidates in batches would remove most of it, with no change to how
ULTK is installed:

- for each rule and cost level, stack the children's values into 2-D arrays, and apply the rule to all combinations
  in one numpy call;
- remove duplicates with a vectorized row hash (then check against known meanings);
- store each cost level's meanings as rows of one array, rather than as separate objects (removing most of the
  ~470 B of overhead per meaning).

Guess: 3 to 5 times faster over strings up to length 12.  Needs a batch version of `MeaningRepresentation` (e.g.
`apply_rule_batch(rule, children_arrays)`).

## Smaller values for large universes

For large universes, memory is the limit, and it is mostly the values themselves (about 80% at length 12, nearly all
at length 20, where each count is about 2 MB), so neither batching nor a compiled language helps much.  Ideas, which
would help in any language:

- **Fewer bits per count**: C-RASP counts are already stored in the smallest integer type, but often fit in 4 bits.
- **Fingerprints only** for meanings that can never be children within the bound (e.g. the target's own meanings, and,
  with a target, the most expensive meanings of other LHSs): keep a 16-byte fingerprint for de-duplication, and
  recompute the value from back-pointers if it is ever needed.
- **Checkpointing**: save each finished cost level, so that long runs can be resumed.  The level structure of the
  enumerators makes this natural.

## Running on a big-memory node

On a node with about 312 GB of memory, each extra size multiplying memory by about 2.6 means about 3 more sizes than
on a 13.5 GB machine, in Python or Rust:

| Strings up to length… | 13.5 GB | 312 GB | Python time | Rust time (estimate) |
|---|---|---|---|---|
| 12 | size 19 (11.6 GB, 5 min) | about size 22 (~200 GB) | about 2 hours | minutes to tens of minutes |
| 20 | size 13 (10.7 GB, 3 min) | about size 16 (~190 GB) | about 1 hour | minutes to tens of minutes |
| 6 | size 19 (1 GB, 3 min) | about size 25 | about 18 hours | under an hour |

So for large universes, Python on the big node reaches about the same sizes as Rust would, only more slowly.  Rust
plus many cores pays off most for small universes (where memory is mostly Python overhead), for many runs (sweeps over
lengths, cost functions or grammars), and for using the cores at all.  Expect well below linear parallel scaling (the
work is limited by memory bandwidth, and multi-socket nodes have non-uniform memory access): perhaps 10 to 20 times on
many cores.

## A Rust (or Mojo) implementation

### Measurements

C-RASP, packed representation, default target:

| | Strings up to length 6, size 17 | Strings up to length 12, size 16 |
|---|---:|---:|
| Time per candidate | 5.8 µs | 10.8 µs |
| …computing the value (numpy) | 3.4 µs | 7.9 µs |
| …enumerator bookkeeping | 2.4 µs | 2.9 µs |
| Value data per stored meaning | 75 B | 4.1 KB |
| Python overhead per stored meaning | about 470 B | about 470 B |
| Share of memory that is value data | about 10% | about 80% |

### Expected gains

- **Speed**: computing a value natively (adding or comparing two ~8 KB arrays, and hashing the result) takes well
  under a microsecond, so about 10 times faster on one core at length 12, and 20 to 30 times at length 6.  Parallel
  evaluation of the candidates of a cost level (e.g. with rayon) gives more.
- **Memory**: about 50 B of overhead per meaning instead of ~470 B: 4 to 5 times less memory for small universes, but
  only about 15% less at length 12, and negligibly less at length 20.

### Effort

- The enumerators are about 1,000 lines of plain data-structure code; perhaps 1,500 to 2,500 lines of Rust.  The
  existing tests are a strong check (exact meanings, costs and chosen expressions).  Matching tie-breaking needs
  insertion-ordered maps (e.g. `indexmap`).  Exact costs map to integers or a rational-number crate.
- C-RASP semantics in Rust (prefix tree, bit-packing, `#` as a running sum along the tree): perhaps 500 to 1,000 lines.
- Python bindings: PyO3 with maturin (and the `numpy` crate) are mature.  The costs are building compiled packages
  for each platform in CI, and contributors needing Rust.  Ship it as an optional package, keeping the pure-Python
  enumerators as the reference and fallback.
- **Mojo**: Python-like syntax (porting would be closer to transliteration) and first-class SIMD, but (as of mid-2026)
  its toolchain, packaging for calling it from Python, and licence were less settled than Rust's.  Prefer Rust.

### Design: how rules and values are typed

Rust has first-class functions (closures, stored as `Box<dyn Fn>` or `Arc<dyn Fn>`), but the rules of one grammar must
share one function type, so the main question is how to type the values they work on.  Three approaches, which
combine:

1. **Closures over a value enum.**  Every rule has the same signature, over an enum of value types:

    ```rust
    #[derive(Clone, PartialEq, Eq, Hash)]
    enum Value {
        Bool(Vec<u64>),   // bit-packed
        Count(Vec<i16>),
    }

    type RuleFn = Arc<dyn Fn(&[&Value]) -> Result<Value, EvalError> + Send + Sync>;

    struct Rule {
        name: String,
        lhs: Symbol,
        rhs: Vec<Symbol>,
        func: RuleFn,
    }
    ```

    A macro can give `Rule.from_callable`-like ergonomics, generating the wrapper from a typed function:
    `rule!("and", |p: &Bits, q: &Bits| -> Bits { p & q })`.

2. **Operations as an enum** (rules as data): `enum Op { And, Or, Not, Le, Add, Count, ... }`, with one `apply`
   function that matches on the operation and the children's values.  The compiler sees every operation; rules can be
   saved, printed and compared; and **Python users could define fast grammars by naming operations**, with no compiled
   Python code.  Only built-in operations are available.

3. **An enumerator generic over a trait** (the Rust version of `MeaningRepresentation`), with no runtime cost:

    ```rust
    trait Semantics {
        type Value: Clone + Eq + std::hash::Hash;
        fn terminal(&self, rule: RuleId) -> Result<Self::Value, EvalError>;
        fn apply(&self, rule: RuleId, children: &[&Self::Value]) -> Result<Self::Value, EvalError>;
    }

    struct AdditiveCostEnumerator<S: Semantics> {
        semantics: S,
        // ...
    }
    ```

    `Value` can be an enum when a domain has several value types:

    ```rust
    enum CraspValue {
        Bools(Bits),
        Counts(Vec<i16>),
    }

    impl Semantics for Crasp {
        type Value = CraspValue;
        fn apply(&self, rule: RuleId, children: &[&CraspValue]) -> Result<CraspValue, EvalError> {
            use CraspValue::*;
            match (&self.ops[rule], children) {
                (Op::And, [Bools(p), Bools(q)]) => Ok(Bools(p.and(q))),
                (Op::Le, [Counts(x), Counts(y)]) => Ok(Bools(Bits::from_le(x, y))),
                (Op::Count, [Bools(p)]) => Ok(Counts(self.tree.prefix_sums(p))),
                // ...
                _ => unreachable!("argument types are checked when the grammar is built"),
            }
        }
        // ...
    }
    ```

    Giving each LHS its own value type, with no enum, is not practical: one enumerator stores and combines values of
    different LHSs in the same data structures.  The grammar builder checks argument types once, as
    `Rule.from_callable` does from type annotations.

**Decision: these are layers, not alternatives.**  Option 3 is how the enumerator talks to any semantics; option 1 is
one way to write a semantics.  So:

- make the enumerators generic over `Semantics` from the start;
- ship a ready-made `ClosureSemantics<V>` (one closure per rule, with the `rule!` macro) as the easy default:

    ```rust
    struct ClosureSemantics<V> {
        terminals: Vec<Option<TerminalFn<V>>>,
        rules: Vec<Option<RuleFn<V>>>,
    }

    impl<V: Clone + Eq + Hash> Semantics for ClosureSemantics<V> {
        type Value = V;
        fn apply(&self, rule: RuleId, children: &[&V]) -> Result<V, EvalError> {
            (self.rules[rule].as_ref().expect("not a terminal"))(children)
        }
        // ...
    }
    ```

- implement `Semantics` directly (with an `Op` enum) for domains that need it: C-RASP, and grammars defined from
  Python by naming operations;
- as the slowest, most general fallback, wrap a Python callable (via PyO3) as a Rust closure.

What decides between closures and operations within a domain is not speed but:

- **Grammars specified from Python**: closures must be compiled Rust; operations can be named from Python.
- **Whole-domain optimizations**: shared precomputed structures (closures can capture these too), different storage
  layouts (e.g. one bit-packed array per cost level), and batch evaluation (which also suits parallelism) are much
  easier when the domain implements `Semantics` itself.
- **Saving and inspecting grammars**: closures cannot be printed, saved or compared; operations can.

### Performance notes

- **Dispatch is not a concern.**  Rule functions work on whole meanings (arrays over referents or prefixes), so
  dispatch (an indirect call for `dyn Fn`, or an enum match) happens once per candidate: a few nanoseconds against
  about a microsecond of array work.  It would matter for very small meanings, or if rules were called per referent.
- **Allocation matters more**: returning a new `Vec` per candidate is often more expensive than the call.  Write into
  a reused buffer (`apply(&self, rule, children, out: &mut Value)`) and copy into storage only when the meaning is new;
  most candidates are duplicates.
- **Parallelism**: the candidates of a cost level are independent, so they can be evaluated in parallel (rayon), then
  merged deterministically (e.g. in order of rule and children) to keep tie-breaking identical.
  `GeneralCostEnumerator`'s priority queue is more sequential, but entries of equal cost could be processed in batches.
- **Hash tables**: with hundreds of millions of meanings, use compact entries (e.g. a 16-byte fingerprint and an index
  into value storage), with values stored contiguously.

### Status

Step 2 below is done as a prototype in `rust/` (see `rust/README.md`): `AdditiveCostEnumerator` generic over a
`Semantics` trait, `ClosureSemantics`, and the C-RASP semantics, with identical results to Python.  Single-threaded, on
the same machine, it is 31 times faster with a third of the memory over strings up to length 6 (size 19), and about 3.5
times faster with 10% less memory over strings up to length 12 (size 18), where it is limited by memory traffic.  `run_parallel`,
with identical results, makes it about 2.5 times faster again on 4 cores (about 7 to 8 times faster than Python over
strings up to length 12 or 20).  Next steps are listed in `rust/README.md`.

### Suggested plan, if needed

1. Try batched evaluation in Python first.
2. If more is needed: a time-boxed Rust prototype of `AdditiveCostEnumerator`, generic over `Semantics`, with C-RASP
   semantics and PyO3 bindings, checked against the Python results and benchmarked on the same machine.
3. Separately, smaller value storage for large universes, which neither language gets past without.
