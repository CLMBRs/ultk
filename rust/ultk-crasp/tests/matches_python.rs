//! Checks that enumerating C-RASP programs in Rust finds exactly what ULTK's Python implementation finds, using the
//! results that the Python benchmarks saved in `src/examples/crasp/outputs/benchmarks`.

use std::path::PathBuf;

use ultk_crasp::{CraspSemantics, CraspValue, PrefixTree, crasp_grammar};
use ultk_enumeration::{AdditiveCostEnumerator, Cost, EnumeratorOptions, SymbolId};

/// The directory of the Python benchmark results.
fn python_outputs() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.join("../../src/examples/crasp/outputs/benchmarks")
}

fn enumerator(max_length: usize) -> AdditiveCostEnumerator<CraspSemantics> {
    let alphabet = ['a', 'b'];
    let grammar = crasp_grammar(&alphabet);
    let semantics =
        CraspSemantics::new(&grammar, PrefixTree::new(&alphabet, max_length)).expect("C-RASP");
    AdditiveCostEnumerator::new(grammar, semantics, EnumeratorOptions::default())
        .expect("valid options")
}

/// Reads an integer field from a line of JSON written by the Python benchmark (whose format is fixed).
fn field(line: &str, name: &str) -> Option<u64> {
    let start = line.find(&format!("\"{name}\": "))? + name.len() + 4;
    let digits: String = line[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

#[test]
fn counts_per_size_match_python() {
    let path = python_outputs().join("length_8_packed.jsonl");
    let results = std::fs::read_to_string(&path).expect("the Python benchmark results");
    let mut enumerator = enumerator(8);
    let grammar = enumerator.grammar().clone();
    let symbol = |name: &str| -> SymbolId { grammar.find_symbol(name).expect("a C-RASP symbol") };
    let mut checked = 0;
    for line in results.lines() {
        let Some(size) = field(line, "size") else {
            continue;
        };
        if size > 12 {
            break;
        }
        let candidates_before = enumerator.num_candidates();
        enumerator.run(size as Cost).expect("no evaluation errors");
        let found = [
            enumerator.num_meanings(grammar.start()) as u64,
            enumerator.num_meanings(symbol("Booleans")) as u64,
            enumerator.num_meanings(symbol("Counts")) as u64,
            enumerator.num_candidates() - candidates_before,
        ];
        let expected = ["languages", "P", "C", "candidates"].map(|name| field(line, name));
        assert_eq!(found.map(Some), expected, "at size {size}");
        checked += 1;
    }
    assert_eq!(checked, 12, "the results cover sizes 1 to 12");
}

#[test]
fn programs_match_python() {
    check_programs(false);
}

#[test]
fn programs_match_python_in_parallel() {
    check_programs(true);
}

/// Checks every program up to size 12 over strings up to length 12, in order, with its minimal expression, enumerated
/// on one thread or (if `parallel`) four.
fn check_programs(parallel: bool) {
    let path = python_outputs().join("programs_length_12.jsonl");
    let python_programs = std::fs::read_to_string(&path).expect("the saved Python programs");
    let mut enumerator = enumerator(12);
    if parallel {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a thread pool");
        pool.install(|| enumerator.run_parallel(12))
            .expect("no evaluation errors");
    } else {
        enumerator.run(12).expect("no evaluation errors");
    }
    let program = enumerator.grammar().start();
    let tree = enumerator.semantics().tree().clone();
    let mut rust_programs = Vec::new();
    for (meaning, value) in enumerator.meanings(program) {
        let CraspValue::Acceptance(accepted) = value else {
            panic!("a program's meaning is an acceptance");
        };
        let mut per_length = vec![0; tree.max_length()];
        for position in 0..tree.len() {
            per_length[tree.length_of(position) - 1] += usize::from(accepted.get(position));
        }
        let per_length: Vec<String> = per_length.iter().map(ToString::to_string).collect();
        rust_programs.push(format!(
            "{{\"size\": {}, \"program\": \"{}\", \"accepted_per_length\": [{}]}}",
            enumerator.state(program, meaning).cost,
            enumerator.expression(program, meaning),
            per_length.join(", ")
        ));
    }
    let python_programs: Vec<&str> = python_programs.lines().take(rust_programs.len()).collect();
    assert_eq!(
        rust_programs.len(),
        1516,
        "the number of languages up to size 12"
    );
    assert_eq!(rust_programs, python_programs);
}
