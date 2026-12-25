#!/usr/bin/env bash
# usage: tools/windows-tests.sh build     on Linux: builds the test programs for Windows, and keeps
#                                         what they print on Linux, in build/windows-tests
#        tools/windows-tests.sh run DIR   on Windows: runs those in DIR, and compares
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/tests.sh
mkdir -p build/tests/searchable

build() {
  local dir=build/windows-tests t here=() there=() jobs=()
  mkdir -p "$dir/linux"
  for t in "${tests[@]}"; do
    here+=("$dir/linux/$t" "tests/$t.rs")
    there+=("$dir/$t.exe" "tests/$t.rs")
  done
  # Here with the plain int8 kernel, and there with the fast one.
  tools/rustc-build.sh "${here[@]}"
  tools/rustc-build.sh --windows --kernel avx2 "${there[@]}" "$dir/kernel-avx2.exe" int8/check/src/main.rs
  tools/rustc-build.sh --windows --kernel wide "$dir/kernel-wide.exe" int8/check/src/main.rs
  rustc --edition 2024 -D warnings --target x86_64-pc-windows-gnu -o "$dir/has-wide.exe" windows/has_wide.rs
  for t in "${tests[@]}"; do
    "$dir/linux/$t" $(arguments "$t") >"$dir/$t.out" & jobs+=($!)
  done
  for t in "${jobs[@]}"; do wait "$t"; done
  rm -r "$dir/linux"
}

run() {
  local t
  for t in "${tests[@]}"; do
    "$1/$t.exe" $(arguments "$t") >"build/tests/$t.out"
    diff "$1/$t.out" "build/tests/$t.out" || { echo "FAILED: $t prints something else on Linux"; exit 1; }
    echo "$t: the same as on Linux"
  done
  "$1/kernel-avx2.exe"
  if "$1/has-wide.exe"; then
    "$1/kernel-wide.exe"
  else
    echo "SKIPPED the kernel for AVX-512 VNNI, which this CPU doesn't have"
  fi
}

case ${1:-} in
  build) build ;;
  run) run "$2" ;;
  *) sed -n '2,4s/^# //p' "$0" >&2; exit 2 ;;
esac
