#!/usr/bin/env bash
# usage: tools/test.sh
#
# Runs every test, from a fresh clone too: it installs the Rattle compiler if that is missing,
# builds each test program, and runs it on the fixtures. If rustc is there, it also builds the
# same source with rustc, and the two programs' outputs have to be identical.
set -euo pipefail
cd "$(dirname "$0")/.."
tools/setup.sh
mkdir -p build/tests
tests=(parity malformed)
declare -A builds

have_rustc=yes
command -v rustc >/dev/null || have_rustc=no
for t in "${tests[@]}"; do
  tools/rattle-build.sh "build/tests/$t" "tests/$t.rs" -O3 >"build/tests/$t.log" 2>&1 &
  builds["$t with rattle"]=$!
  if [ $have_rustc = yes ]; then
    tools/rustc-build.sh "build/tests/$t-rustc" "tests/$t.rs" >"build/tests/$t-rustc.log" 2>&1 &
    builds["$t with rustc"]=$!
  fi
done
failed=no
for name in "${!builds[@]}"; do
  wait "${builds[$name]}" || { echo "FAILED to build $name"; failed=yes; }
done
if [ $failed = yes ]; then cat build/tests/*.log; exit 1; fi

for t in "${tests[@]}"; do
  echo "== $t"
  "build/tests/$t" tests/fixtures/*.ntr | tee "build/tests/$t.out"
  if [ $have_rustc = yes ]; then
    "build/tests/$t-rustc" tests/fixtures/*.ntr >"build/tests/$t-rustc.out"
    diff "build/tests/$t.out" "build/tests/$t-rustc.out" >&2 ||
      { echo "FAILED: rattle and rustc disagree on $t"; exit 1; }
    echo "rattle and rustc agree"
  else
    echo "SKIPPED the comparison with rustc, which isn't installed"
  fi
done
echo "all tests passed"
