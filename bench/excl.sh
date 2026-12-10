#!/usr/bin/env bash
# Run a timing measurement exclusively: several agents share this machine, and two concurrent
# benchmarks corrupt each other's numbers. Usage: bench/excl.sh <command...>
# Takes a lock directory (stale after 30 min), runs the command, releases the lock.
# Builds and tests go through `heavy` as usual and do NOT need this; timing runs need both:
#   bench/excl.sh heavy target/release/examples/bench_acoustic ...
LOCK="${TMPDIR:-/tmp}/kokoro-bench.lock"
while ! mkdir "$LOCK" 2>/dev/null; do
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then rmdir "$LOCK" 2>/dev/null; continue; fi
  sleep 3
done
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
"$@"
