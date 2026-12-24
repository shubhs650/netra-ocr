#!/usr/bin/env bash
# usage: tools/test.sh
#
# Runs every test, from a fresh clone too: it installs the Rattle compiler if that is missing,
# builds each test program, and runs it. If rustc is there, it also builds the
# same source with rustc, and the two programs' outputs have to be identical.
set -euo pipefail
cd "$(dirname "$0")/.."
# Benchmark pages and what rivals read in them must never reach training: see benchmark/README.md.
if grep -rIi "netra[-_]bench" train; then
  echo "FAILED: train/ uses the benchmark's folder"
  exit 1
fi
tools/setup.sh
mkdir -p build/tests/searchable
tests=(parity malformed pipe reading odd_pages jpeg deflate pdf documents structure)
declare -A builds
arguments() {
  case $1 in
    pipe) echo build/tests ;;
    reading) echo tests/fixtures/reading.txt ;;
    odd_pages) echo tests/fixtures/models ;;
    jpeg) echo tests/fixtures/jpeg ;;
    deflate) ;;
    pdf) echo build/tests/searchable ;;
    documents) echo build/tests ;;
    structure) echo models/structure.ntr tests/fixtures/structure.z ;;
    *) echo tests/fixtures/*.ntr ;;
  esac
}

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

# All of them run at the same time, and then their outputs are shown in order.
declare -A runs
for t in "${tests[@]}"; do
  "build/tests/$t" $(arguments "$t") >"build/tests/$t.out" 2>&1 &
  runs["$t"]=$!
  if [ $have_rustc = yes ]; then
    "build/tests/$t-rustc" $(arguments "$t") >"build/tests/$t-rustc.out" 2>&1 &
    runs["$t-rustc"]=$!
  fi
done
for t in "${tests[@]}"; do
  echo "== $t"
  status=0
  wait "${runs[$t]}" || status=$?
  cat "build/tests/$t.out"
  [ $status = 0 ] || { echo "FAILED: $t"; exit 1; }
  if [ $have_rustc = yes ]; then
    wait "${runs[$t-rustc]}" || status=$?
    diff "build/tests/$t.out" "build/tests/$t-rustc.out" >&2 ||
      { echo "FAILED: rattle and rustc disagree on $t"; exit 1; }
    [ $status = 0 ] || { echo "FAILED: $t with rustc"; exit 1; }
    echo "rattle and rustc agree"
  else
    echo "SKIPPED the comparison with rustc, which isn't installed"
  fi
done
if command -v python3 >/dev/null; then
  python3 -c '
import json, xml.dom.minidom
json.load(open("build/tests/sample.json", encoding="utf-8"))
xml.dom.minidom.parse("build/tests/sample.hocr")'
  echo "the JSON and hOCR samples are well-formed"
  python3 tests/page_source.py
  if python3 -c 'import pypdfium2_raw' 2>/dev/null; then
    python3 tests/folders.py
    python3 tests/scans.py
    python3 tests/text_layers.py
    python3 tests/searchable.py build/tests/searchable
    python3 tests/pictures.py
  else
    echo "SKIPPED tests/scans.py, text_layers.py, searchable.py, pictures.py and folders.py, which need pypdfium2"
  fi
fi
echo "all tests passed"
