#!/usr/bin/env bash
# usage: train/pack_formulas.sh [TO]
#
# Packs what make_formulas.py and make_formula_pages.py made into five archives in TO/formula-archives
# (/mnt/project-files/data by default), with formulas.sha256 and formulas.files beside them: the checksum and the
# number of files of each. The shared folder shows many small files to other sessions only slowly, so a copy of
# the folders could arrive in part without an error. upload.sh sends the archives as they are, and checks each.
set -euo pipefail
data=$(realpath "${NETRA_DATA:-$(dirname "$0")/../../netra-data}")
to=${1:-/mnt/project-files/data}/formula-archives
work=$(mktemp -d "${TMPDIR:-/tmp}/pack.XXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$to"
: >"$work/formulas.sha256"
: >"$work/formulas.files"
pack() { # NAME FOLDER PART
  local name=$1.tar
  [ -d "$2/$3" ] || { echo "$2/$3 is missing" >&2; exit 1; }
  # Files that a program is still writing end in .part.
  tar -C "$2" --exclude='*.part' --exclude='*.part.npz' -cf "$work/$name" "$3"
  sha256sum "$work/$name" | sed "s|$work/||" >>"$work/formulas.sha256"
  echo "$name $(tar -tf "$work/$name" | grep -vc '/$')" >>"$work/formulas.files"
  cp "$work/$name" "$to/$name.part"
  mv -f "$to/$name.part" "$to/$name"
  rm "$work/$name"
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
