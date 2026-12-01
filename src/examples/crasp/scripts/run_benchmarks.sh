#!/bin/bash
# Reproduce the results in crasp/BENCHMARKS.md.  Run from the src/examples directory:
#     bash crasp/scripts/run_benchmarks.sh
# Each run is limited to 13.5 GB of virtual memory, so that running out of memory ends the run cleanly.
set -x
OUT=crasp/outputs/benchmarks
MEMORY_LIMIT_KB=13500000
mkdir -p $OUT

# all strings up to length 20, with both representations
for REPRESENTATION in basic packed; do
  ( ulimit -v $MEMORY_LIMIT_KB; python -m crasp.scripts.benchmark --max_length 20 --max_cost 20 \
      --representation $REPRESENTATION --output $OUT/length_20_$REPRESENTATION.jsonl )
done

# smaller universes
for LENGTH in 6 8 10 12; do
  ( ulimit -v $MEMORY_LIMIT_KB; python -m crasp.scripts.benchmark --max_length $LENGTH --max_cost 19 \
      --output $OUT/length_${LENGTH}_packed.jsonl )
done

# without a target (enumerating every meaning of every type), for comparison
for LENGTH in 12 20; do
  ( ulimit -v $MEMORY_LIMIT_KB; python -m crasp.scripts.benchmark --max_length $LENGTH --max_cost 20 --no_target \
      --output $OUT/length_${LENGTH}_packed_no_target.jsonl )
done

# every program up to size 16 over strings up to length 12, and the minimal programs for named languages among them,
# checked on all strings up to length 20
( ulimit -v $MEMORY_LIMIT_KB; python -m crasp.scripts.benchmark --max_length 12 --max_cost 16 \
    --output $OUT/programs_length_12_run.jsonl --programs_output $OUT/programs_length_12.jsonl )
rm $OUT/programs_length_12_run.jsonl
( ulimit -v $MEMORY_LIMIT_KB; python -m crasp.scripts.find_named_languages --programs $OUT/programs_length_12.jsonl \
    --verify_length 20 --merge_length 5 --output $OUT/named_languages.json )
