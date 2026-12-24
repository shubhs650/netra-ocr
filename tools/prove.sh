#!/usr/bin/env bash
# usage: tools/prove.sh [kernel [THREADS]]   prove the int8 kernels, then test and time them
#        tools/prove.sh dev                  only recheck their proofs after an edit, in seconds
#        tools/prove.sh engine               prove the engine memory safe, as build/netra-proved
#        tools/prove.sh bench                the same for bench/network.rs and bench/page.rs,
#                                            as build/network-proved and build/page-proved
#
# Each program is built twice. The one whose name ends in -wide needs AVX-512 VNNI, and would crash
# on a CPU without it. tools/has-wide.sh tells whether this one has it.
#
# The first run in a session also checks Rattle's own logic and library, which takes 6 to 10 minutes
# on 4 cores. All of it takes 12 GB of memory and 11 GB of disk with the compiler, and needs the
# hosts releases.bazel.build, bcr.bazel.build, github.com and static.rust-lang.org.
set -euo pipefail
cd "$(dirname "$0")/.."
tools/setup.sh
home="${RATTLE_HOME:-$HOME/rattle-toolchain}"

version=$(cat .bazelversion)
sha=7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c
bazel="$home/bazel-$version"
if [ ! -x "$bazel" ]; then
  curl -fsSL -o "$bazel.part" \
    "https://releases.bazel.build/$version/release/bazel-$version-linux-x86_64"
  echo "$sha  $bazel.part" | sha256sum -c -
  chmod +x "$bazel.part"
  mv "$bazel.part" "$bazel"
fi

run() {
  local command=$1; shift
  "$bazel" "$command" --override_module=rattle="$home/rattle/rattle" \
    --incompatible_strict_action_env --symlink_prefix=build/bazel- "$@"
}

# Builds root targets for both kinds of CPU, and copies each to build/NAME-proved.
programs() {
  local pair targets=()
  for pair in "$@"; do targets+=("//:${pair%%=*}" "//:${pair%%=*}.wide"); done
  run build "${targets[@]}"
  for pair in "$@"; do
    cp -f "build/bazel-bin/${pair%%=*}" "build/${pair#*=}-proved"
    cp -f "build/bazel-bin/${pair%%=*}.wide" "build/${pair#*=}-proved-wide"
  done
}

mkdir -p build
case ${1:-kernel} in
  kernel)
    run build //int8/check //int8/check:check.wide
    echo "== for AVX2" && build/bazel-bin/int8/check/check "${2:-1}"
    if tools/has-wide.sh; then
      echo "== for AVX-512 VNNI" && build/bazel-bin/int8/check/check.wide "${2:-1}"
    else
      echo "SKIPPED the kernel for AVX-512 VNNI, which this CPU doesn't have. Its proof is checked."
    fi ;;
  dev) run run //int8:int8.dev ;;
  engine) programs engine=netra ;;
  bench) programs bench_network=network bench_page=page ;;
  *) sed -n '2,6s/^# //p' "$0"; exit 2 ;;
esac
