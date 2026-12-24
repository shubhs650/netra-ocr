#!/usr/bin/env bash
# Install the prebuilt Rattle compiler. Safe to run again in every new session.
set -euo pipefail
DIR="${RATTLE_HOME:-$HOME/rattle-toolchain}"
SHA=90d6f508b55c08c34d7ed2f948891975eb593b5cfc6d047a7a9200d4191fb03c
URL=https://github.com/Decryptu/rattle-prebuilt/releases/latest/download/rattle-bootstrapped.tar.zst
[ -x "$DIR/rattle/rattle/build/rattle" ] && { echo "toolchain ready: $DIR"; exit 0; }
command -v zstd >/dev/null || { apt-get update -qq; apt-get install -y -qq zstd; }
mkdir -p "$DIR"; cd "$DIR"
curl -fsSL -o r.tar.zst "$URL"
echo "$SHA  r.tar.zst" | sha256sum -c -
tar --zstd -xf r.tar.zst
rm r.tar.zst
echo "toolchain ready: $DIR"
