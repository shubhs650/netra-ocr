#!/usr/bin/env bash
# usage: train/gpu/upload.sh [FOLDER]
#
# Sends the lines that our own sessions made, and then lets the jobs begin that wait for them. FOLDER has a
# folder for each kind, as make_lines.py describes them. It can run again after a stop.
#
# Beside FOLDER is benchmark-keys, made by `benchmark/overlap.py --keys`. With it the machine leaves out what the
# benchmarks have too, so nothing starts without it. lines.sha256 beside it names the files of lines to send.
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
# Formulas: the plain LaTeX of each paper, and the drawn ones with the test part.
formulas=${NETRA_FORMULAS:-/mnt/project-files/data/formulas}
for kind in texts drawn pages; do
  if [ -d "$formulas/$kind" ]; then $pod put "$formulas/$kind" "$home/data/formulas"; else echo "formulas/$kind is missing"; fi
done
# Pages of arXiv papers with the place of each formula, for the page network (make_formula_pages.py). They are many
# small files, so they go in one archive, which stays there so that a second run doesn't send it again.
regions=${NETRA_REGIONS:-/mnt/project-files/data/regions}
for kind in arxiv-math arxiv-math-test; do
  if [ -d "$regions/$kind" ]; then
    pack=$(mktemp -d)
    tar -cf "$pack/$kind.tar" -C "$regions" "$kind"
    $pod put "$pack/$kind.tar" "$home/data"
    $pod run "mkdir -p $home/data/regions && tar -xf $home/data/$kind.tar -C $home/data/regions"
    rm -r "$pack"
  else echo "regions/$kind is missing"; fi
done
$pod run "touch $home/data/work/uploaded"
