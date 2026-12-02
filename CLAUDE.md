# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ULTK (Unnatural Language ToolKit) is a Python library for computational semantic typology research — specifically for "efficient communication" analyses that explain natural language structure in terms of competing pressures: minimizing cognitive complexity vs. maximizing communicative accuracy.

## Commands

```bash
# Install all dependencies (including dev group for tests)
uv sync --group dev

# Run all tests
uv run pytest src/tests/

# Run a single test file
uv run pytest src/tests/test_language.py

# Run a single test by name
uv run pytest src/tests/test_language.py::TestLanguage::test_name

# Format code (Black is enforced via CI on PRs)
black src/
```

Tests are discovered automatically by pytest from `src/tests/`. The CI workflow runs `uv run pytest src/tests/` from the repo root.

### Rust

`rust/` is a Cargo workspace with a Rust port of the enumeration code (see `rust/README.md`). Run these from `rust/`; CI (`.github/workflows/rust.yml`) runs all three:

```bash
cargo test
cargo fmt
cargo clippy --all-targets -- -D warnings
```

Rust code follows Google's Rust style guide, condensed with this repository's choices in `rust/STYLE.md`; read it before writing Rust here.

## Architecture

### Two Main Modules

**`ultk.language`** — Core data structures for semantic representations:
- `semantics.py`: `Referent` (immutable semantic object), `Universe` (collection of Referents with a prior distribution), `Meaning` (mapping from Universe to arbitrary type T — e.g., booleans for truth values)
- `language.py`: `Expression` (form + meaning pair), `Language` (frozenset of Expressions sharing a Universe). Helper `aggregate_expression_complexity()` bridges language and effcomm.
- `sampling.py`: Generators for all meanings, expressions, and languages from a universe — used to enumerate the full hypothesis space.
- `grammar/`: A probabilistic context-free grammar (PCFG) framework for building expressions as programs in a Language of Thought. `grammar.py` defines `Rule` and `Grammar`/`GrammaticalExpression`; `likelihood.py` provides scoring functions; `inference.py` handles MDL/Bayesian inference. `enumeration.py` provides `AdditiveCostEnumerator` (for costs that are sums of positive rule costs, e.g. expression length) and `GeneralCostEnumerator` (for any cost computed monotonically from children's costs, e.g. depth), which enumerate meanings (not expressions) in order of cost to find a minimal expression for each meaning. Both take a `target` LHS, by default the grammar's start symbol: meanings of other LHSs are only found as far as they can be part of a target expression within the cost bound (A*-style pruning), which is much faster; `target=None` finds every meaning of every LHS. `Grammar.get_minimal_expressions` wraps the former, with its `lhs` as the target.

**`ultk.effcomm`** — Efficient communication analysis tools:
- `agent.py`: RSA (Rational Speech Act) agents — `LiteralSpeaker`, `LiteralListener`, `PragmaticSpeaker`, `PragmaticListener` — represented as weight matrices.
- `informativity.py`: `informativity()` and `communicative_success()` — compute how well a language supports communication (vectorized as `diag(prior) @ S @ R ⊙ U`).
- `tradeoff.py`: Pareto front computation (`pareto_optimal_languages`, `non_dominated_2d`, `dominates`) for simplicity/informativeness trade-off analysis.
- `optimization.py`: `EvolutionaryOptimizer` — iterative algorithm to approximate the Pareto frontier via mutations (`AddExpression`, `RemoveExpression`).
- `sampling.py`: `get_hypothetical_variants()` — generates null-hypothesis languages by permuting speaker weight matrices.
- `analysis.py`: Aggregation utilities for building results DataFrames.

**`ultk.util`**:
- `frozendict.py`: `FrozenDict` — an immutable dict used extensively as keys in frozen dataclasses.
- `io.py`: I/O helpers.

### Key Design Patterns

- Core objects (`Universe`, `Meaning`, `Expression`) are **frozen/immutable** (`@dataclass(frozen=True)` or manual `_frozen` flag), enabling hashing and use as dict keys.
- `Meaning` stores its mapping as a `tuple[T, ...]` indexed parallel to `Universe.referents`, with `_ref_to_idx` for O(1) lookup. Access via `meaning[referent]`.
- `Language` stores expressions as a `frozenset` — order-independent, hashable.
- Grammar rules are defined via Python type annotations; `Rule.from_callable()` introspects function signatures to build rules automatically.

### Rust port

`rust/ultk-enumeration` ports `AdditiveCostEnumerator` (generic over a `Semantics` trait, the counterpart of `MeaningRepresentation`; `ClosureSemantics` gives one closure per rule, and `ClosureGrammar` builds a grammar with it from rules written as `rule!("and": bool, bool -> bool, |p, q| p & q)`, like Python's `Grammar.from_module`; `run_parallel` evaluates candidates on a rayon thread pool with results identical to `run`), and `rust/ultk-crasp` ports the C-RASP example (grammar, packed prefix-tree semantics, and a `crasp_benchmark` binary with the same output as `benchmark.py`). It finds exactly the same meanings, costs and minimal expressions as Python; `rust/ultk-crasp/tests/matches_python.rs` checks this against the saved outputs in `src/examples/crasp/outputs/benchmarks/`, so keep those in sync with the Python code. There are no Python bindings yet.

### Examples

`src/examples/` contains complete worked analyses:
- `indefinites/` — efficient communication analysis of indefinite pronouns
- `modals/` — semantic universals for modals
- `learn_quant/` — quantifier learning
- `crasp/` — minimal C-RASP programs; a multi-type grammar with custom vectorized `MeaningRepresentation`s (`representations/basic.py`, `representations/packed.py`), and benchmarks (`BENCHMARKS.md`)
