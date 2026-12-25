#!/usr/bin/env bash
# usage: tools/rustc-build.sh [--kernel plain|avx2|wide] [--windows] OUTPUT ROOT_FILE [OUTPUT ROOT_FILE ..]
#
# Builds the same source as tools/rattle-build.sh with rustc. That is a check on the Rattle compiler,
# and also gives programs for Windows. With `avx2` or `wide`, they have the fast int8 kernels of
# int8/rustc. `wide` needs a CPU with AVX-512 VNNI.
set -euo pipefail
cd "$(dirname "$0")/.."
kernel=plain
flags=(--edition 2024 -Zcrate-attr='feature(portable_simd)' -C opt-level=3 -C panic=abort
       -D warnings -A unused-features)
while [[ ${1:-} == --* ]]; do
  case $1 in
    --kernel) kernel=$2; shift ;;
    --windows) flags+=(--target x86_64-pc-windows-gnu -C strip=symbols) ;;
    *) break ;;
  esac
  shift
done
[ $# -gt 0 ] && [ $(($# % 2)) = 0 ] || { sed -n '2s/^# //p' "$0" >&2; exit 2; }
case $kernel in
  plain) flags+=(-C target-cpu=x86-64-v3) ;;
  avx2) flags+=(-C target-cpu=x86-64-v3 --cfg 'feature="int8"') ;;
  wide) flags+=(-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+avx512vbmi
                --cfg 'feature="int8"' --cfg 'feature="wide"') ;;
  *) echo "rustc-build: no kernel '$kernel'" >&2; exit 2 ;;
esac

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export RUSTC_BOOTSTRAP=1
if [ $kernel != plain ]; then
  rustc "${flags[@]}" --crate-type rlib --crate-name int8 -o "$work/libint8.rlib" int8/rustc/lib.rs
  flags+=(--extern "int8=$work/libint8.rlib")
fi
rustc "${flags[@]}" --crate-type rlib --crate-name netra -o "$work/libnetra.rlib" src/lib.rs
flags+=(--extern "netra=$work/libnetra.rlib" -L "$work")
jobs=()
while [ $# -gt 0 ]; do
  mkdir "$work/${#jobs[@]}"
  # In a folder of its own, since rustc puts other files beside its output.
  { rustc "${flags[@]}" --crate-name app -o "$work/${#jobs[@]}/app.exe" "$2" &&
    mv "$work/${#jobs[@]}/app.exe" "$1"; } &
  jobs+=($!)
  shift 2
done
for job in "${jobs[@]}"; do wait "$job"; done
