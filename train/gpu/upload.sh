#!/usr/bin/env bash
# usage: train/gpu/upload.sh [FOLDER]
#
# Sends the lines that our own sessions made, and then lets the jobs begin that wait for them. FOLDER has a
# folder for each kind, as make_lines.py describes them. It can run again after a stop.
#
# Beside FOLDER is benchmark-keys, made by `benchmark/overlap.py --keys`. With it the machine leaves out what the
# benchmarks have too, so nothing starts without it. Also beside it is formula-archives, made by
# `train/pack_formulas.sh`.
set -euo pipefail
from=${1:-/mnt/project-files/data/lines}
home=${NETRA_POD_HOME:-/workspace/netra}
pod="python $(dirname "$0")/pod.py"
[ -e "$from/../benchmark-keys/keys.npy" ] || { echo "$from/../benchmark-keys/keys.npy is missing" >&2; exit 1; }
$pod put "$(realpath "$from/../benchmark-keys")" "$home/data"
for kind in val-clean val-mixed real-test pdf-test short-test pdf-short-test real-test-languages \
  broad real pdf short pdf-short; do
  if [ -d "$from/$kind" ]; then $pod put "$from/$kind" "$home/data/lines"; else echo "$kind is missing"; fi
done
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
