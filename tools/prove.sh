#!/usr/bin/env bash
# usage: tools/prove.sh [kernel [THREADS]]   prove the int8 kernel, then test and time it
#        tools/prove.sh dev                  only recheck its proofs after an edit, in seconds
#        tools/prove.sh engine               prove the engine memory safe, as build/netra-proved
#        tools/prove.sh bench                the same for bench/network.rs and bench/page.rs,
#                                            as build/network-proved and build/page-proved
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

mkdir -p build
case ${1:-kernel} in
  kernel) run build //int8/check && build/bazel-bin/int8/check/check "${2:-1}" ;;
  dev) run run //int8:int8.dev ;;
  engine) run build //:engine && cp -f build/bazel-bin/engine build/netra-proved ;;
  bench)
    run build //:bench_network //:bench_page
    for name in network page; do cp -f "build/bazel-bin/bench_$name" "build/$name-proved"; done ;;
  *) sed -n '2,6s/^# //p' "$0"; exit 2 ;;
esac
