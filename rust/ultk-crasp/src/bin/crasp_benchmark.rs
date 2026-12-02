//! Benchmark enumerating C-RASP programs over all strings up to some length: the Rust counterpart of
//! `src/examples/crasp/scripts/benchmark.py`, with the same output format.
//!
//! For each program size, writes one line of JSON with the number of distinct meanings of each type found so far, the
//! number of candidates computed at that size, the time taken, and the peak memory used.  Optionally, also saves every
//! program found (with how many strings of each length it accepts), in the same format as the Python script.
//!
//! From the `rust` directory, e.g.:
//!
//! ```text
//! cargo run --release --bin crasp_benchmark -- --max-length 12 --max-cost 14 --programs-output programs.jsonl
//! ```

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

use ultk_crasp::{CraspSemantics, CraspValue, PrefixTree, crasp_grammar};
use ultk_enumeration::{AdditiveCostEnumerator, Cost, EnumeratorOptions, Target};

const USAGE: &str = "usage: crasp_benchmark [--max-length N] [--max-cost N] [--no-target] [--threads N] \
[--level-time-budget SECONDS] [--output FILE] [--programs-output FILE]";

/// The command-line arguments.
struct Arguments {
    max_length: usize,
    max_cost: Cost,
    no_target: bool,
    /// The number of threads to enumerate with (1 uses `run`, more use `run_parallel`).
    threads: usize,
    level_time_budget: f64,
    output: Option<String>,
    programs_output: Option<String>,
}

fn parse_arguments() -> Result<Arguments, String> {
    let mut arguments = Arguments {
        max_length: 12,
        max_cost: 14,
        no_target: false,
        threads: 1,
        level_time_budget: f64::INFINITY,
        output: None,
        programs_output: None,
    };
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        if word == "--no-target" {
            arguments.no_target = true;
            continue;
        }
        let value = words
            .next()
            .ok_or_else(|| format!("{word} needs a value"))?;
        let invalid = |_| format!("invalid value for {word}: {value:?}");
        match word.as_str() {
            "--max-length" => arguments.max_length = value.parse().map_err(invalid)?,
            "--max-cost" => arguments.max_cost = value.parse().map_err(invalid)?,
            "--threads" => arguments.threads = value.parse().map_err(invalid)?,
            "--level-time-budget" => {
                arguments.level_time_budget = value
                    .parse()
                    .map_err(|_| format!("invalid value for {word}: {value:?}"))?;
            }
            "--output" => arguments.output = Some(value),
            "--programs-output" => arguments.programs_output = Some(value),
            _ => return Err(format!("unknown argument {word:?}")),
        }
    }
    Ok(arguments)
}

/// The peak memory of this process (its high-water mark of resident memory), in GB, as Python's
/// `resource.getrusage(...).ru_maxrss` reports it; 0 if it cannot be read (e.g. not on Linux).
fn peak_memory_gb() -> f64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    let peak_kilobytes = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|value| {
            value
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<f64>()
                .ok()
        });
    peak_kilobytes.unwrap_or(0.0) / f64::from(1 << 20)
}

/// Rounds to two decimal places, as the Python script does.
fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// Writes a string as a JSON string literal.
fn json_string(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            _ => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}

fn run(arguments: &Arguments) -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Box<dyn Write> = match &arguments.output {
        Some(path) => Box::new(BufWriter::new(File::create(path)?)),
        None => Box::new(io::stdout()),
    };
    let mut programs_output = match &arguments.programs_output {
        Some(path) => Some(BufWriter::new(File::create(path)?)),
        None => None,
    };

    let start = Instant::now();
    let alphabet = ['a', 'b'];
    let grammar = crasp_grammar(&alphabet);
    let tree = PrefixTree::new(&alphabet, arguments.max_length);
    let lengths: Vec<usize> = (0..tree.len())
        .map(|position| tree.length_of(position))
        .collect();
    let num_strings = tree.len();
    let semantics = CraspSemantics::new(&grammar, tree)?;
    let program = grammar.start();
    let booleans = grammar
        .find_symbol("Booleans")
        .ok_or("no Booleans symbol")?;
    let counts = grammar.find_symbol("Counts").ok_or("no Counts symbol")?;
    let options = EnumeratorOptions {
        target: if arguments.no_target {
            Target::AllSymbols
        } else {
            Target::StartSymbol
        },
        ..EnumeratorOptions::default()
    };
    let mut enumerator = AdditiveCostEnumerator::new(grammar, semantics, options)?;
    // a pool of worker threads, which `run_parallel` uses when called inside `pool.install`
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(arguments.threads)
        .build()?;
    writeln!(
        output,
        "{{\"max_length\": {}, \"representation\": \"rust\", \"target\": {}, \"threads\": {}, \"strings\": {num_strings}, \
\"setup_seconds\": {:?}}}",
        arguments.max_length,
        !arguments.no_target,
        arguments.threads,
        round2(start.elapsed().as_secs_f64()),
    )?;
    output.flush()?;

    let mut enumeration_seconds = 0.0;
    let mut saved_programs = 0;
    for cost in 1..=arguments.max_cost {
        let candidates_before = enumerator.num_candidates();
        let level_start = Instant::now();
        if arguments.threads > 1 {
            pool.install(|| enumerator.run_parallel(cost))?;
        } else {
            enumerator.run(cost)?;
        }
        let level_seconds = level_start.elapsed().as_secs_f64();
        enumeration_seconds += level_seconds;
        writeln!(
            output,
            "{{\"size\": {cost}, \"languages\": {}, \"P\": {}, \"C\": {}, \"candidates\": {}, \"level_seconds\": {:?}, \
\"total_seconds\": {:?}, \"peak_memory_gb\": {:?}}}",
            enumerator.num_meanings(program),
            enumerator.num_meanings(booleans),
            enumerator.num_meanings(counts),
            enumerator.num_candidates() - candidates_before,
            round2(level_seconds),
            round2(enumeration_seconds),
            round2(peak_memory_gb()),
        )?;
        output.flush()?;

        // saving programs is not timed
        if let Some(programs_output) = programs_output.as_mut() {
            let new_programs: Vec<_> = enumerator.meanings(program).skip(saved_programs).collect();
            for (meaning, value) in new_programs {
                let CraspValue::Acceptance(accepted) = value else {
                    return Err("a program's meaning is not an acceptance".into());
                };
                let mut per_length = vec![0_usize; arguments.max_length];
                for (position, &length) in lengths.iter().enumerate() {
                    per_length[length - 1] += usize::from(accepted.get(position));
                }
                let per_length: Vec<String> =
                    per_length.iter().map(|count| count.to_string()).collect();
                writeln!(
                    programs_output,
                    "{{\"size\": {}, \"program\": {}, \"accepted_per_length\": [{}]}}",
                    enumerator.state(program, meaning).cost,
                    json_string(&enumerator.expression(program, meaning)),
                    per_length.join(", "),
                )?;
            }
            saved_programs = enumerator.num_meanings(program);
            programs_output.flush()?;
        }

        if enumerator.is_saturated() {
            break;
        }
        if level_seconds > arguments.level_time_budget {
            writeln!(
                output,
                "{{\"stopped\": {}}}",
                json_string(&format!(
                    "size {cost} took more than {}s",
                    arguments.level_time_budget
                )),
            )?;
            break;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments = match parse_arguments() {
        Ok(arguments) => arguments,
        Err(message) => {
            eprintln!("{message}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
