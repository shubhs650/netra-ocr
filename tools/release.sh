#!/usr/bin/env bash
# usage: tools/release.sh VERSION
#
# Packs what someone needs to read PDFs, without any compiler, into
# build/netra-ocr-VERSION-x86_64-linux.tar.gz: the proved engine for both kinds of CPU, the
# models, the page source, `ocr` and all licenses. It builds the engine first if need be, as
# `tools/prove.sh engine` does.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# = 1 ] || { sed -n '2s/^# //p' "$0" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "release: commit your changes first" >&2; exit 1; }

programs=(build/netra-proved build/netra-proved-wide)
for program in "${programs[@]}"; do
  [ -x "$program" ] && [ -z "$(find src programs int8 -newer "$program" -print -quit)" ] && continue
  tools/prove.sh engine
  touch "${programs[@]}"
  break
done

name=netra-ocr-$1-x86_64-linux
rm -rf "build/$name"
mkdir -p "build/$name/build" "build/$name/tools" "build/$name/docs"
cp "${programs[@]}" "build/$name/build/"
cp tools/has-wide.sh "build/$name/tools/"
cp -r ocr models page-source LICENSE README.md DATA_LICENSES.md "build/$name/"
rm -rf "build/$name/page-source/__pycache__"
cp docs/MODEL_CARD.md docs/BENCHMARK.md docs/OUTPUT.md docs/PIPE.md "build/$name/docs/"
git rev-parse HEAD >"build/$name/COMMIT"

# The engine holds Rattle's standard library, and that holds ported code of other projects.
tools/setup.sh >&2
library="${RATTLE_HOME:-$HOME/rattle-toolchain}/rattle/rattle"
mkdir "build/$name/licenses"
cp "$library/LICENSE" "$library/NOTICE" "build/$name/licenses/"
(cd "$library" && find library -path '*/third_party/*' -type f -regextype posix-extended \
  -regex '.*/((UN)?LICENSE|COPYING|COPYRIGHT|NOTICE|AUTHORS)[^/]*' -print0) |
  tar -C "$library" --null -T - -c | tar -C "build/$name/licenses" -x
cat >"build/$name/licenses/README.md" <<'END'
The programs in `build/` hold parts of [Rattle](https://github.com/anthropics/rattle)'s standard
library, under the Apache License 2.0. Here are its license and its notice, and in `library/` the
licenses of the projects from which it has ported code. Our own code and models are under the
license in the folder above.
END
# The same commit gives the same archive.
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git log -1 --format=%ct)" \
  -C build -c "$name" | gzip -n9 >"build/$name.tar.gz"
rm -rf "build/$name"
(cd build && sha256sum "$name.tar.gz")
