#!/usr/bin/env bash
# usage: tools/rattle-build.sh OUTPUT ROOT_FILE [compiler options, such as -O3]
#
# Compiles the standard library, the engine library (crate `netra`, src/lib.rs) and one
# program whose root is ROOT_FILE, with no proofs. Always pass -O3 when measuring speed.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RATTLE_HOME:-$HOME/rattle-toolchain}/rattle/rattle"; L="$R/library"
out=$1; root=$2; shift 2
export GLIBC_TUNABLES=glibc.malloc.top_pad=67108864:glibc.malloc.hugetlb=1:glibc.malloc.tcache_count=1000
exec "$R/build/rattle" build --unproved --crate-name app --output "$out" \
  --library-crates core,os,access,heap,global,alloc,std "$@" \
  core="$L/core/src/lib.rt" os="$L/os/src/lib.rt",core access="$L/access/src/lib.rt",core,os \
  heap="$L/heap/src/lib.rt",core,access,os global="$L/global/src/lib.rt",core \
  alloc="$L/alloc/src/lib.rt",core,global std="$L/std/src/lib.rt",core,access,alloc,global,heap,os \
  netra=src/lib.rs,core,std app="$root",core,std,netra
