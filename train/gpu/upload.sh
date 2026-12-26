#!/usr/bin/env bash
# usage: train/gpu/upload.sh [FOLDER]
#
# Sends the lines that our own sessions made, and then lets the jobs begin that wait for them. FOLDER has a
# folder for each kind, as make_lines.py describes them. It can run again after a stop.
#
# Beside FOLDER is benchmark-keys, made by `benchmark/overlap.py --keys`. With it the machine leaves out what the
# benchmarks have too, so nothing starts without it. lines.sha256 beside it names the files of lines to send, and
# formula-archives, made by `train/pack_formulas.sh`, holds the formulas and the pages with their places.
set -euo pipefail
from=${1:-/mnt/project-files/data/lines}
home=${NETRA_POD_HOME:-/workspace/netra}
pod="python $(dirname "$0")/pod.py"
[ -e "$from/../benchmark-keys/keys.npy" ] || { echo "$from/../benchmark-keys/keys.npy is missing" >&2; exit 1; }
$pod put "$(realpath "$from/../benchmark-keys")" "$home/data"
# The shared folder can show a session only part of its files for a while, so the lines go only if each file of
# lines.sha256 is there in full, and the machine checks them again once they are there.
sums=$(realpath "$from/../lines.sha256")
[ -e "$sums" ] || { echo "$sums is missing: make it with sha256sum in $from" >&2; exit 1; }
(cd "$from" && sha256sum -c --quiet "$sums") || { echo "the lines in $from aren't what $sums says" >&2; exit 1; }
kinds=$(awk '{ split($2, part, "/"); print part[1] }' "$sums" | sort -u)
for kind in $kinds; do $pod put "$from/$kind" "$home/data/lines"; done
$pod put "$sums" "$home/data"
$pod run "cd $home/data/lines && sha256sum -c --quiet ../lines.sha256"
# Formulas, and pages with the place of each formula, as archives that train/pack_formulas.sh made: the shared folder
# shows many small files to other sessions only slowly, so a copy of the folders could miss some without an error.
# Each archive is checked here and on the machine, and stays there, so that a second run doesn't send it again.
packs=${NETRA_FORMULA_ARCHIVES:-$from/../formula-archives}
[ -e "$packs/formulas.sha256" ] || { echo "$packs/formulas.sha256 is missing: train/pack_formulas.sh makes it" >&2; exit 1; }
(cd "$packs" && sha256sum -c --quiet formulas.sha256) || { echo "an archive in $packs is missing or not whole" >&2; exit 1; }
while read -r sum name; do
  case $name in arxiv-math*) into=regions ;; *) into=formulas ;; esac
  $pod put "$packs/$name" "$home/data/archives" </dev/null
  $pod run "cd $home/data/archives && echo '$sum  $name' | sha256sum -c --quiet - && mkdir -p $home/data/$into && tar -xf $name -C $home/data/$into" </dev/null
done <"$packs/formulas.sha256"
$pod run "touch $home/data/work/uploaded"
