# ULTK in Rust

A Rust port of ULTK's semantics-first enumeration (`ultk.language.grammar.enumeration`), for speed: for every meaning
expressible by a grammar, find an expression of minimal cost.  This is the prototype planned in
`design/enumeration-future-work.md` ("Suggested plan", step 2): `AdditiveCostEnumerator`, the C-RASP example, and a
benchmark, checked against the Python implementation.  It is independent of the Python package; nothing in ULTK uses it
yet.

## Layout

```
rust/
├── Cargo.toml            the workspace: shared settings, dependencies and lints
├── rustfmt.toml          formatting settings
├── STYLE.md              the style rules this code follows (Google's Rust style guide, condensed)
├── ultk-enumeration/     library crate: grammars, the Semantics trait, and the enumerator; knows no domain
│   ├── src/
│   │   ├── lib.rs                        crate documentation and re-exports only
│   │   ├── grammar.rs                    Grammar, Rule, SymbolId, RuleId
│   │   ├── semantics.rs                  the Semantics trait (Rust's MeaningRepresentation) and EvalError
│   │   ├── closure_semantics.rs          ClosureSemantics: a Semantics given by one closure per rule
│   │   └── additive_cost_enumerator.rs   AdditiveCostEnumerator
│   └── tests/            checks against brute-force enumeration, and of targets
└── ultk-crasp/           library crate: the C-RASP grammar and a fast semantics for it, plus a benchmark binary
    ├── src/
    │   ├── lib.rs
    │   ├── prefix_tree.rs                the strings, as a tree of prefixes
    │   ├── bits.rs, counts.rs            packed Boolean and integer values
    │   ├── crasp_semantics.rs            crasp_grammar() and CraspSemantics
    │   └── bin/crasp_benchmark.rs        the counterpart of src/examples/crasp/scripts/benchmark.py
    └── tests/matches_python.rs           checks against the results saved by the Python benchmarks
```

### Why it is structured this way

The code is split so that each piece can be used on its own, from Rust now and from Python later:

- **`ultk-enumeration` is the reusable core.**  It depends only on two small crates (`indexmap` and `ahash`) and knows
  nothing about any domain or about Python.  A grammar is plain data (`Grammar`), and meanings are supplied through the
  `Semantics` trait, which the enumerator is generic over (so calls to it cost nothing at run time).  Any Rust program
  can depend on it.
- **Each domain is its own crate**, like `ultk-crasp`, implementing `Semantics` with whatever representation suits it
  (here, bit-packed values at every prefix).  Domains that don't need special speed can use `ClosureSemantics`, giving
  one closure per rule, instead of writing a crate.
- **Binaries are thin.**  `crasp_benchmark` only parses arguments, runs the enumerator and writes JSON, so the same
  library code could be driven from elsewhere.
- **Python bindings, when we want them, will be one more crate** (e.g. `ultk-python`), built with
  [PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs) into a Python extension module.  It would depend on the
  crates above and translate between Python and Rust: build a `Grammar` from rule names and types, pick a semantics
  (e.g. C-RASP by name, or a Python callable wrapped as a closure, which is slow but general), run the enumerator, and
  return costs and expressions.  Keeping PyO3 out of the core crates means they stay usable (and testable) without
  Python, and that the bindings can change without touching the algorithms.  To make that easy, the public API uses
  owned data and small integer identifiers (`SymbolId`, `RuleId`, `MeaningId`) rather than long-lived borrows.

## Commands

From this directory (with a Rust toolchain from <https://rustup.rs>):

```bash
cargo test
```

```bash
cargo fmt
```

```bash
cargo clippy --all-targets -- -D warnings
```

```bash
cargo doc --no-deps --open
```

To benchmark (always build with `--release`; debug builds are many times slower):

```bash
cargo run --release --bin crasp_benchmark -- --max-length 12 --max-cost 16
```

The options are `--max-length`, `--max-cost`, `--no-target` (enumerate every meaning of every type),
`--level-time-budget SECONDS`, `--output FILE` and `--programs-output FILE`, as in the Python script.

## Using the library

```rust
use ultk_crasp::{CraspSemantics, PrefixTree, crasp_grammar};
use ultk_enumeration::{AdditiveCostEnumerator, EnumeratorOptions};

let grammar = crasp_grammar(&['a', 'b']);
let semantics = CraspSemantics::new(&grammar, PrefixTree::new(&['a', 'b'], 12))?;
let mut enumerator = AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())?;
enumerator.run(14)?;
let programs = enumerator.grammar().start();
for (meaning, _) in enumerator.meanings(programs) {
    println!("{}", enumerator.expression(programs, meaning));
}
```

`EnumeratorOptions` sets rule costs (by default 1 each), the target (by default the start symbol, as in Python) and
what to do when a meaning cannot be computed.  See the crate documentation (`cargo doc`) for the rest.

## Correctness

The Rust enumerator finds exactly what the Python one finds, including which minimal expression is chosen for each
meaning:

- `ultk-crasp/tests/matches_python.rs` checks the counts of meanings and candidates at every size against
  `src/examples/crasp/outputs/benchmarks/length_8_packed.jsonl`, and every program up to size 12 (with its expression
  and the strings it accepts) against `programs_length_12.jsonl`, line by line.
- By hand, `crasp_benchmark --max-length 12 --max-cost 16 --programs-output ...` writes a file byte-for-byte identical
  to `programs_length_12.jsonl` (all 43,731 programs up to size 16), and the counts per size match the Python benchmark
  exactly up to size 19 over strings up to length 6, and size 18 over strings up to length 12.
- `ultk-enumeration/tests` checks minimal costs against brute-force enumeration (with unit and sparse costs), and that a
  target changes nothing for the target's meanings.

## Performance

Both run single-threaded on the same machine (a cloud container reporting an Intel Xeon @ 2.30 GHz), on 2 December
2026, C-RASP with the default target:

| Strings up to length… | Size ≤ | Python time | Rust time | Speed-up | Python peak memory | Rust peak memory |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 19 | 135 s | 4.4 s | 31× | 1.04 GB | 0.35 GB |
| 12 | 16 | 13.4 s | 3.6 s | 3.7× | 0.74 GB | 0.62 GB |
| 12 | 18 | 102 s | 31 s | 3.3× | 4.54 GB | 4.15 GB |

This matches the expectations in the design notes for small universes, where Python's per-candidate overhead dominates,
and for memory, which for large universes is mostly the values themselves.  For large universes the speed-up is smaller
than expected (about 3.5× rather than 10×): each candidate reads two or three child values of about 8 KB, scattered over
hundreds of MB, and writes and hashes another, so the loop is limited by memory traffic rather than computation.
Building for the specific CPU (`RUSTFLAGS="-C target-cpu=native"`) made no difference.

## Next steps

- **Parallelism**: evaluate the candidates of each cost level on several threads, then merge the new meanings in the
  order a single thread would find them, so results stay identical.  On a many-core node, this is where most of the
  remaining speed-up is.  Ordering the candidates in cache-sized blocks (merging in the same way) should also help
  memory traffic.
- **Cheaper hashing**: hashing about 8 KB per candidate takes about 15% of the time; hashing a sample of each value
  (equal values still have equal hashes) would cut most of it.
- **Smaller values** for large universes, and checkpointing long runs (see the design notes).
- **`GeneralCostEnumerator`** (non-additive costs such as depth), and Python bindings (see above).
