# Benchmarks: how far can C-RASP enumeration go?

These benchmarks measure enumerating C-RASP programs in order of size, over universes of *all* binary strings (alphabet {a, b}) up to some maximum length, with `ultk.language.grammar.enumeration.AdditiveCostEnumerator`, with programs (`bool`) as its target.

**In short:** directly over all 2,097,150 strings up to length 20, enumeration reaches programs of size 13 in about 3 minutes, and then runs out of memory.  But up to the sizes we can reach, longer strings barely distinguish more programs: enumerating over strings up to length 12 reaches size 19 in about 5 minutes, and every named language's minimal program found among those up to size 16 is also correct, and minimal, on all strings up to length 20.  Enumerating only the sub-programs that programs within the size bound can use (the enumerator's `target`) is what makes this possible: it is about 14 times faster and uses about 14 times less memory than enumerating every meaning of every type.

## Contents

- [Setup](#setup)
- [Results](#results)
    - [Strings up to length 20](#strings-up-to-length-20)
    - [Smaller universes](#smaller-universes)
    - [Enumerating only what programs need](#enumerating-only-what-programs-need)
    - [Minimal programs for named languages](#minimal-programs-for-named-languages)
    - [Which programs short strings cannot tell apart](#which-programs-short-strings-cannot-tell-apart)
- [Main findings](#main-findings)
- [Reproducing these results](#reproducing-these-results)

## Setup

- **Grammar**: `grammar.py` (Definition 3.1 of Yang & Chiang 2024, plus `accept`), with every rule costing 1, so a program's size is its number of nodes.
- **Universes**: all binary strings of length 1 to *L*, for *L* = 6, 8, 10, 12 and 20 (126 to 2,097,150 strings).
- **Representations** (`representations/`):
    - `basic`: `BasicCRASPRepresentation`, one numpy value per distinct prefix (`bool` or `int64`).
    - `packed`: `PackedCRASPRepresentation`, the same values with Booleans bit-packed and counts in the smallest integer type that holds them.

    Both compute values with the grammar's own rule functions (see `representations/prefix.py`), and give exactly the same results as each other and as `GrammaticalExpression.evaluate` (checked in `src/tests/test_crasp_example.py`).
- **Target**: programs (`bool`), the grammar's start symbol, which is the enumerator's default target.  A predicate needs at least one more node to become a program (`accept(P)`), and a count at least three more (e.g. `accept(<=(C, 1))`), so when enumerating programs up to size *n*, the enumerator only finds predicates up to size *n* − 1 and counts up to size *n* − 3 (see the docstring of `AdditiveCostEnumerator`).  The programs found, their sizes and their minimal programs are exactly the same as without a target ([checked](#enumerating-only-what-programs-need) in `src/tests/test_crasp_example.py`).
- **Machine**: a Linux cloud container with 4 vCPUs (reported as Intel Xeon @ 2.10 GHz) and 15 GB of memory, no swap; Python 3.13.18, numpy 2.3.5.  Enumeration is single-threaded.
- **Limits**: each run was limited to 13.5 GB of virtual memory (`ulimit -v`), so running out of memory ends it cleanly.
- **Measurements** (`scripts/benchmark.py`): for each size, the number of distinct meanings of each type found so far, the time spent enumerating (excluding setup, such as building the universe), and the peak memory of the process.  "Languages" counts distinct meanings of whole programs, i.e. distinct sets of accepted strings.
- **Date and code**: 1 December 2026, at commit `087dd1c` (branch `claude/enumeration-pruning`).

**Absolute times depend on the machine.**  These runs are on shared cloud machines, and the same code can run at quite different speeds on different ones (earlier runs of these benchmarks on a container reporting an Intel Xeon @ 2.30 GHz were up to 1.5 times faster).  The ratios between runs (between sizes, universes or representations) are more stable than the absolute times.  When updating these results, record the commit and CPU of the run.

## Results

### Strings up to length 20

All 2,097,150 binary strings of length 1 to 20.  Building the universe takes about 25 seconds and 1.5 GB, not included below.  "Counts" is the number of count-valued sub-programs found, i.e. those which programs of that size can use.

| Size ≤ | Languages | Counts | Time, packed | Peak memory, packed | Time, basic | Peak memory, basic |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 16 | 6 | 0.2 s | 1.5 GB | 0.5 s | 1.6 GB |
| 7 | 29 | 19 | 0.5 s | 1.5 GB | 1.5 s | 1.8 GB |
| 8 | 71 | 42 | 1.3 s | 1.5 GB | 4.2 s | 2.3 GB |
| 9 | 147 | 92 | 3.5 s | 1.6 GB | 11 s | 3.4 GB |
| 10 | 300 | 239 | 9.8 s | 2.0 GB | 31 s | 6.3 GB |
| 11 | 635 | 624 | 26 s | 2.9 GB | out of memory | |
| 12 | 1,516 | 1,526 | 71 s | 5.1 GB | | |
| 13 | 3,388 | 3,908 | 192 s | 10.7 GB | | |
| 14 | | | out of memory | | | |

Size 14 would need about 10,000 count-valued sub-programs of about 2 MB each, or about 21 GB.

### Smaller universes

All with the packed representation.  The number of languages found at each size:

| Size ≤ | *L* = 6 | *L* = 8 | *L* = 10 | *L* = 12 | *L* = 20 |
|---:|---:|---:|---:|---:|---:|
| 10 | 300 | 300 | 300 | 300 | 300 |
| 11 | 635 | 635 | 635 | 635 | 635 |
| 12 | 1,475 | 1,516 | 1,516 | 1,516 | 1,516 |
| 13 | 3,224 | 3,378 | 3,388 | 3,388 | 3,388 |
| 14 | 7,009 | 7,628 | 7,701 | 7,701 | |
| 15 | 15,478 | 17,940 | 18,224 | 18,256 | |
| 16 | 34,153 | 42,291 | 43,552 | 43,731 | |
| 17 | 74,874 | 98,902 | 103,563 | 104,326 | |
| 18 | 165,201 | 234,747 | 251,708 | 255,047 | |
| 19 | 361,934 | 556,413 | 611,252 | 624,219 | |

Time and peak memory to reach each size:

| Size ≤ | *L* = 6 | *L* = 8 | *L* = 10 | *L* = 12 | *L* = 20 |
|---:|---:|---:|---:|---:|---:|
| 13 | 0.37 s, 0.1 GB | 0.41 s, 0.1 GB | 0.50 s, 0.1 GB | 1.1 s, 0.1 GB | 192 s, 10.7 GB |
| 15 | 3.1 s, 0.1 GB | 3.0 s, 0.1 GB | 3.8 s, 0.2 GB | 7.2 s, 0.3 GB | |
| 17 | 23 s, 0.2 GB | 24 s, 0.3 GB | 28 s, 0.6 GB | 44 s, 1.8 GB | |
| 18 | 60 s, 0.5 GB | 70 s, 0.7 GB | 76 s, 1.5 GB | 118 s, 4.5 GB | |
| 19 | 167 s, 1.0 GB | 183 s, 1.7 GB | 208 s, 3.7 GB | 320 s, 11.6 GB | |

Runs for *L* ≤ 12 were stopped at size 19; size 20 over strings up to length 12 would need about 30 GB.

### Enumerating only what programs need

The same runs (packed representation), with and without programs as the target:

| | Strings up to length 12, size ≤ 16 | Strings up to length 20, size ≤ 10 |
|---|---:|---:|
| Counts found, without target | 1,220,819 | 3,908 |
| Counts found, with target | 67,591 | 239 |
| Time, without target | 241 s | 162 s |
| Time, with target | 17 s | 9.8 s |
| Peak memory, without target | 10.1 GB | 9.3 GB |
| Peak memory, with target | 0.74 GB | 2.0 GB (of which 1.5 GB is the universe) |
| Furthest size before running out of memory, without target | 16 | 10 |
| Furthest size before running out of memory, with target | 19 or more (stopped) | 13 |

With a target, the counts found at each size are those found without one three sizes earlier, and the predicates those found one size earlier.  Since counts are most of the meanings, this saves about three sizes' worth of growth, i.e. a factor of about 2.6³ ≈ 17 in count-valued meanings.  (The results are in `outputs/benchmarks/length_<L>_packed_no_target.jsonl`.)

### Minimal programs for named languages

The languages in `languages.py`, found among the 43,731 programs up to size 16 enumerated over strings up to length 12 (`scripts/find_named_languages.py`), and then checked on all 2,097,150 strings up to length 20.  **Every program below is correct on all strings up to length 20, and therefore also minimal for them**: any program correct up to length 20 is also correct up to length 12, so none can be smaller.

| Language | Size | Minimal program |
|---|---:|---|
| ends in b | 2 | `accept(Q_b)` |
| contains a b | 5 | `accept(<=(1, #(Q_b)))` |
| at most one b | 5 | `accept(<=(#(Q_b), 1))` |
| length exactly 1 | 5 | `accept(<=(#(true), 1))` |
| only a's (a\*) | 6 | `accept(not(<=(1, #(Q_b))))` |
| length at least 2 | 6 | `accept(not(<=(#(true), 1)))` |
| at least as many a's as b's | 6 | `accept(<=(#(Q_b), #(Q_a)))` |
| more a's than b's | 7 | `accept(not(<=(#(Q_a), #(Q_b))))` |
| starts with a | 9 | `accept(<=(1, #(not(<=(1, #(Q_b))))))` |
| at least twice as many a's as b's | 9 | `accept(<=(#(Q_b), -(#(Q_a), #(Q_b))))` |
| a\*b\* | 9 | `accept(<=(#(<=(1, #(Q_b))), #(Q_b)))` |
| b\*a\* | 9 | `accept(<=(#(<=(1, #(Q_a))), #(Q_a)))` |
| exactly one b | 10 | `accept(and(<=(1, #(Q_b)), <=(#(Q_b), 1)))` |
| some a before some b | 10 | `accept(not(<=(#(<=(1, #(Q_a))), #(Q_a))))` |
| every prefix has at least as many a's as b's | 10 | `accept(<=(#(true), #(<=(#(Q_b), #(Q_a)))))` |
| equal numbers of a's and b's | 12 | `accept(and(<=(#(Q_a), #(Q_b)), <=(#(Q_b), #(Q_a))))` |
| last symbol is a strict majority | 14 | `accept(not(<=(max(#(Q_a), #(Q_b)), ?(Q_a, #(Q_b), #(Q_a)))))` |
| a\*b\*a\* | 15 | `accept(<=(#(Q_b), #(and(Q_b, <=(#(<=(1, #(Q_b))), #(Q_b))))))` |
| aⁿbⁿ | 15 | `accept(and(<=(#(Q_a), #(Q_b)), <=(#(<=(1, #(Q_b))), #(Q_a))))` |
| Dyck-1 (a = open, b = close) | 15 | `accept(<=(max(#(Q_a), #(Q_b)), #(and(Q_b, <=(#(Q_b), #(Q_a))))))` |
| first symbol equals last symbol | 16 | `accept(<=(#(true), ?(Q_a, #(<=(1, #(Q_a))), #(<=(1, #(Q_b))))))` |
| even number of a's (parity) | — | no program of size ≤ 16 |

Some of these use C-RASP in neat ways:
- **starts with a**: there is at least one position where no b has appeared yet.
- **a\*b\***: the number of positions from the first b on is at most the number of b's, i.e. every position from the first b on is a b.
- **every prefix has at least as many a's as b's**: the number of positions whose prefix has at least as many a's as b's equals the length.
- **first symbol equals last symbol**: the conditional `?` chooses, depending on the last symbol, which count to compare with the length.

### Which programs short strings cannot tell apart

Enumeration treats two programs as equivalent if they accept the same strings in the universe, so a smaller universe can merge programs that a larger one distinguishes.  The 43,731 languages found over strings up to length 12 are only 23,344 on strings up to length 5.  The smallest examples all involve the constant 2, `+(1, 1)`:

| Program | Size | Same as, up to length 5 | Size | First differ on |
|---|---:|---|---:|---|
| `accept(true)` | 2 | `accept(<=(min(#(Q_a), #(Q_b)), +(1, 1)))` | 10 | `aaabbb` |
| `accept(<=(#(Q_a), #(Q_b)))` | 6 | `accept(<=(#(Q_a), min(#(Q_b), +(1, 1))))` | 10 | `aaabbb` |
| `accept(<=(#(Q_a), +(1, 1)))` | 7 | `accept(<=(#(Q_a), max(#(Q_b), +(1, 1))))` | 10 | `aaabbb` |

For example, `min(#a, #b) <= 2` holds of every string up to length 5, but not of `aaabbb`.

## Main findings

1. **Memory, not time, is the limit.**  Almost all memory holds the values of count-valued sub-programs, at about one byte per prefix even when packed, and their number grows by a factor of about 2.6 per unit of size.  Enumeration is single-threaded, so more cores would not help; on this 15 GB machine, the limit is size 13 over strings up to length 20, and size 19 or 20 over strings up to length 12.
2. **Enumerating only what programs need saves about three sizes.**  Counts can only be part of a program with at least three more nodes, so they are only needed up to three sizes below the bound.  This makes enumeration 14 to 17 times faster and uses about 14 times less memory (over strings up to length 12, at size 16), without changing the programs found.
3. **The packed representation is about 3 times faster than the basic one, and uses much less memory**, over strings up to length 20 (e.g. 9.8 s and 2.0 GB versus 31 s and 6.3 GB to reach size 10, of which 1.5 GB is the universe itself).  It reaches size 13, where the basic one runs out of memory at size 11.
4. **For small programs, long strings add nothing.**  Over strings up to length 6 and up to length 20, enumeration finds exactly the same languages at every size up to 11, and over strings up to length 8, at every size up to 12.  A larger universe can only split meanings apart, never merge them, so equal counts mean the two universes group programs identically.  Up to size 14, strings up to length 10 and up to length 12 give the same languages; at size 15 they first differ (18,224 versus 18,256).
5. **The length needed grows slowly with program size**, roughly with the largest constant a program of that size can build: short strings cannot distinguish comparisons with constants that are larger than their counts can be (see the table above).
6. **Recommended workflow for large universes**: enumerate over a moderate universe (strings up to length 10 or 12), and then check the programs of interest on the large one, as `find_named_languages --verify_length` does.  A program that passes the check is minimal for the large universe too.  This goes about 6 sizes further than enumerating over the large universe directly.
7. **Growth per size**: each extra unit of size multiplies the number of meanings, candidates and time by about 2.5 to 2.7.

## Reproducing these results

From the `src/examples` directory, with the project's environment (e.g. after `uv sync`):

```bash
uv run bash crasp/scripts/run_benchmarks.sh
```

This runs every benchmark above (about 32 minutes on the machine described), writing the results to `outputs/benchmarks/`:

- `length_<L>_<representation>.jsonl` (and `..._no_target.jsonl`, without a target): one line per size, from `scripts/benchmark.py`.  The first line describes the run.  A run that ran out of memory ends without a line for the size it was working on.
- `named_languages.json`: the minimal programs for the named languages, and the merged programs, from `scripts/find_named_languages.py`.
- `programs_length_12.jsonl`: every program up to size 16 found over strings up to length 12 (about 7 MB).

Individual runs, e.g.:

```bash
python -m crasp.scripts.benchmark --max_length 12 --max_cost 14 --programs_output programs.jsonl
python -m crasp.scripts.find_named_languages --programs programs.jsonl --verify_length 20
```
