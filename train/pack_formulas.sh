#!/usr/bin/env bash
# usage: train/pack_formulas.sh [TO]
#
# Packs what make_formulas.py and make_formula_pages.py made into archives in TO/formula-archives
# (/mnt/project-files/data by default), with formulas.sha256 and formulas.files beside them: the checksum and the
# number of files of each. The shared folder shows many small files to other sessions only slowly, so a copy of
# the folders could arrive in part without an error. upload.sh sends the archives as they are, and checks each.
#
# The shared folder refuses files of 500 MB or more ("File too large"), so each folder is cut into pieces of at most
# MOST bytes of files: NAME.000.tar, NAME.001.tar and so on. Each piece is an archive of its own, and unpacking all
# pieces of a name in one place gives the whole folder.
set -euo pipefail
data=$(realpath "${NETRA_DATA:-$(dirname "$0")/../../netra-data}")
to=${1:-/mnt/project-files/data}/formula-archives
MOST=${MOST:-400000000}
work=$(mktemp -d "${TMPDIR:-/tmp}/pack.XXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$to"
# The lists go first, so that a folder that is half made never looks whole.
rm -f "$to/formulas.sha256" "$to/formulas.files" "$to"/*.tar "$to"/*.part
: >"$work/formulas.sha256"
: >"$work/formulas.files"
pack() { # NAME FOLDER PART
  [ -d "$2/$3" ] || { echo "$2/$3 is missing" >&2; exit 1; }
  # Files that a program is still writing end in .part.
  (cd "$2" && find "$3" -type f ! -name '*.part' ! -name '*.part.npz' -printf '%s\t%p\n') | sort -t$'\t' -k2 >"$work/all"
  [ -s "$work/all" ] || { echo "$2/$3 is empty" >&2; exit 1; }
  awk -F'\t' -v most="$MOST" -v out="$work/$1" '
    { if (size > 0 && size + $1 > most) { n++; size = 0 }
      size += $1; print $2 > sprintf("%s.%03d.list", out, n) }' "$work/all"
  for list in "$work/$1".*.list; do
    local name
    name=$(basename "$list" .list).tar
    tar -C "$2" -cf "$work/$name" -T "$list"
    sha256sum "$work/$name" | sed "s|$work/||" >>"$work/formulas.sha256"
    echo "$name $(wc -l <"$list")" >>"$work/formulas.files"
    cp "$work/$name" "$to/$name.part"
    mv -f "$to/$name.part" "$to/$name"
    rm "$work/$name" "$list"
  done
}
pack formula-texts "$data/formulas" texts
pack formula-drawn "$data/formulas" drawn
pack formula-pages "$data/formulas" pages
pack arxiv-math "$data/regions" arxiv-math
pack arxiv-math-test "$data/regions" arxiv-math-test
cp "$work/formulas.files" "$to/formulas.files"
cp "$work/formulas.sha256" "$to/formulas.sha256"
(cd "$to" && sha256sum -c --quiet formulas.sha256)
cat "$to/formulas.files"
