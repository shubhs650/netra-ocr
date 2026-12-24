#!/usr/bin/env bash
# usage: tools/rustc-build.sh OUTPUT ROOT_FILE
#
# Builds the same source as tools/rattle-build.sh with rustc, as a check on the Rattle compiler.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1; root=$2
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export RUSTC_BOOTSTRAP=1
flags=(--edition 2024 -Zcrate-attr='feature(portable_simd)' -C opt-level=3 -C panic=abort
       -C target-cpu=x86-64-v3 -D warnings -A unused-features)
rustc "${flags[@]}" --crate-type rlib --crate-name netra -o "$work/libnetra.rlib" src/lib.rs
rustc "${flags[@]}" --crate-name app --extern "netra=$work/libnetra.rlib" -o "$out" "$root"
