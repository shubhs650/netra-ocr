#!/usr/bin/env bash
# usage: bench/run.sh PROGRAM [ARGUMENTS]     builds bench/PROGRAM.rs with -O3 and runs it
#        RUSTC=1 bench/run.sh ..              the same with rustc, to compare
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
program=$1; shift
mkdir -p "$root/build"
if [ -n "${RUSTC:-}" ]; then
  "$root/tools/rustc-build.sh" "$root/build/bench-$program-rustc" "bench/$program.rs"
  exec "$root/build/bench-$program-rustc" "$@"
fi
"$root/tools/rattle-build.sh" "$root/build/bench-$program" "bench/$program.rs" -O3 2> >(grep -v "^note: this build checks no proof" >&2)
exec "$root/build/bench-$program" "$@"
