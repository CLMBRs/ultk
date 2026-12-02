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
│   │   ├── closure_grammar.rs            ClosureGrammar: builds a Grammar and its ClosureSemantics together
│   │   ├── rule_macro.rs                 the rule! macro, for writing rules with their closures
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
  (here, bit-packed values at every prefix).  Domains that don't need special speed can instead define each rule with
  its meaning as a closure, e.g. `rule!("and": bool, bool -> bool, |p, q| p & q)`, and build the grammar and its
  semantics together with `ClosureGrammar` (the counterpart of Python's `Grammar.from_module`), without writing a
  crate.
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

On one machine (a cloud container with 4 cores, reporting an Intel Xeon @ 2.30 GHz), on 2 December 2026, C-RASP with
the default target.  Python is `benchmark.py` (packed representation); Rust is `crasp_benchmark` with `--threads 1`
(`run`) and `--threads 4` (`run_parallel`).  Times exclude setup (about 23 s in Python over strings up to length 20,
and negligible in Rust).  The machine is shared, so times vary by about 15% between runs.

| Strings up to length… | Size ≤ | Python | Rust, 1 thread | Rust, 4 threads | Python memory | Rust memory (1 / 4 threads) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 19 | 135 s | 4.7 s (29×) | 2.0 s (68×) | 1.04 GB | 0.35 / 0.39 GB |
| 12 | 18 | 102 s | 32 s (3.2×) | 12.5 s (8.1×) | 4.54 GB | 4.15 / 4.25 GB |
| 20 | 13 | 184 s | 59 s (3.1×) | 25 s (7.3×) | 10.68 GB | 9.31 / 9.33 GB |

In every case, the counts of meanings and candidates at every size are identical, and `--programs-output` writes a
file byte-for-byte identical to Python's.

- **One thread**: Rust is about 30 times faster than Python over small universes, where Python's per-candidate
  overhead dominates, but about 3 times faster over large ones, where each candidate reads two or three child values
  (of about 8 KB at length 12, and 2 MB at length 20), scattered over GBs of memory, and writes and hashes another: the
  loop is limited by memory traffic rather than computation.  Building for the specific CPU
  (`RUSTFLAGS="-C target-cpu=native"`) made no difference.
- **Four threads** are about 2.3 to 2.6 times faster than one.  The rest is lost to memory bandwidth, which the
  threads share, and to the parts that stay sequential: merging each rule's new meanings (hashing them again), and
  storing them.  Parallelism costs at most about 10% more memory (each chunk holds its new meanings until the merge).
- **Memory** is mostly the values themselves for large universes, so Rust saves only about 10% there; over small
  universes, where Python's per-object overhead dominates, it uses a third as much.

## Parallelism

`run_parallel` gives exactly the same results as `run`, using the threads of a [rayon](https://docs.rs/rayon) thread
pool (one per CPU by default; `crasp_benchmark --threads N` builds a pool of `N`).  For each rule at each cost level,
the enumerator numbers the rule's candidates (combinations of children) in the order `run` would visit them, splits
them into contiguous chunks (8 per thread, of at least 16 candidates), and evaluates the chunks in parallel.  Each
thread only reads the meanings found so far, and keeps its chunk's new meanings, in order, to itself.  The chunks'
results are then merged in order, keeping the first occurrence of each meaning, which is exactly the one `run` would
have kept.  Cost levels themselves stay sequential, since each level needs the meanings of all earlier ones.

## Next steps

- **More from parallelism**: merge and store each rule's new meanings in parallel too (e.g. by hash shards), and visit
  candidates in cache-sized blocks to reduce memory traffic (merging in the same way).  Measure scaling on a node with
  many cores.
- **Cheaper hashing**: hashing about 8 KB per candidate takes about 15% of the time; hashing a sample of each value
  (equal values still have equal hashes) would cut most of it.
- **Smaller values** for large universes, and checkpointing long runs (see the design notes).
- **`GeneralCostEnumerator`** (non-additive costs such as depth), and Python bindings (see above).
