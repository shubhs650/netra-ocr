#!/usr/bin/env bash
# usage: train/gpu/rehearse.sh [PLAN]
#
# Runs every job of the plan in miniature on this computer, in 5 to 10 minutes: a dozen steps of each training, and a
# few books, papers and shards. It needs what `upload.sh` would send in ../netra-data/lines, and the fonts and texts,
# the archives of DocLayNet, FinTabNet.c and PubTables-1M (its "val" part is enough), and build/netra. Without these,
# only the jobs for pages and tables fail.
# The results are worthless. It shows that each command works and finds what the ones before it left.
set -euo pipefail
cd "$(dirname "$0")/../.."
plan=$(realpath "${1:-train/gpu/plan.toml}")
data=$(realpath "${NETRA_DATA:-../netra-data}")
small=$(mktemp -d "${TMPDIR:-/tmp}/rehearsal.XXXX")
trap 'rm -rf "$small"' EXIT
mkdir -p "$small/lines" "$small/work" "$small/runs"
# The first N shards of a folder. A `find | sort | head` would end the rehearsal under pipefail once there are many.
first_of() {
  local files=("$1"/*.npz)
  if [ -e "${files[0]}" ]; then printf '%s\n' "${files[@]:0:$2}"; fi
}
for part in fonts text pdfs scans benchmark-keys; do [ -e "$data/$part" ] && ln -s "$data/$part" "$small/$part"; done
# The jobs remove archives that they have used, so these are links to single files.
for part in doclaynet pubtables fintabnet; do
  mkdir "$small/$part"
  for file in "$data/$part"/*.{zip,json,gz}; do [ -e "$file" ] && ln -s "$file" "$small/$part"; done
done
# The small part of PubTables-1M stands in for its 22 GB of images to train with.
for kind in Images Annotations; do ln -sf "$data/pubtables/${kind}_Val.tar.gz" "$small/pubtables/${kind}_Train.tar.gz"; done
for facts in "$data"/fonts*.json; do [ -e "$facts" ] && cp "$facts" "$small"; done
# One shard of each kind is enough.
for kind in "$data"/lines/*/; do
  [ -d "$kind" ] || continue
  first=$(first_of "$kind" 1)
  [ -n "$first" ] && mkdir -p "$small/lines/$(basename "$kind")" && ln -s "$first" "$small/lines/$(basename "$kind")/"
done
rm -rf "$small"/lines/{real-more,real-languages,pdf-more,latin-pdf,broad-more} # the jobs make these
# Formulas: the plain LaTeX of all papers, and one shard of each part that our sessions drew.
if [ -d "$data/formulas/texts" ]; then
  mkdir -p "$small/formulas"
  ln -s "$data/formulas/texts" "$small/formulas/texts"
  for kind in drawn pages; do
    for part in train test; do
      first=$(first_of "$data/formulas/$kind/$part" 1)
      [ -n "$first" ] && mkdir -p "$small/formulas/$kind/$part" && ln -s "$first" "$small/formulas/$kind/$part/"
    done
  done
fi
# A few pages with the place of each formula.
for kind in arxiv-math arxiv-math-test; do
  [ -d "$data/regions/$kind" ] || continue
  mkdir -p "$small/regions/$kind"
  first_of "$data/regions/$kind" 4 | xargs -r ln -s -t "$small/regions/$kind"
done
touch "$small/work/uploaded"
export NETRA_DATA=$small REHEARSAL=1 OMP_NUM_THREADS=1 OPENCV_LOG_LEVEL=ERROR
export SMALL_TRAIN="--steps 12 --checks 1 --columns 2500 --check-lines 12 --loaders 1"
export SMALL_SPEED="--columns 2048 --seconds 1" SMALL_BOOKS="--books 2" SMALL_PAPERS="--documents 2" SMALL_SHARDS=1
export SMALL_FORMULA="--steps 12 --checks 1 --check-count 12 --limit 300 --pixels 100000"
export SMALL_DRAW="--limit 200 --cores 2" SMALL_QUANTIZE="--count 16 --check 16 --threads 1"
export SMALL_PAGES="--count 24" SMALL_TABLES="--count 40" SMALL_PAPER_PAGES="--count 2"
export SMALL_SIGHT="--steps 3 --checks 1 --pixels 600000 --check-count 4 --loaders 1"
# Without the numbers of the benchmarks' pages none is left out, which doesn't matter here, as nothing of it is kept.
if [ ! -e "$small/benchmark-keys" ]; then
  mkdir -p "$small/benchmark-keys"
  python -c "import numpy, sys; numpy.save(sys.argv[1], numpy.zeros(0, numpy.uint64))" "$small/benchmark-keys/keys.npy"
fi
python train/gpu/supervise.py "$plan" --work "$small/work" --cores "${CORES:-12}" --every 0.5 --wait 1 --patience 0.02 --quiet 0.05
python - "$small/work" <<'P'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
jobs = json.loads((work / "state.json").read_text())["jobs"]
bad = [name for name, job in jobs.items() if job["state"] != "done"]
for name in bad:
    log = work / "logs" / f"{name}.log"
    print(f"\n--- {name}: {jobs[name]['state']}", log.read_text()[-1500:] if log.exists() else "never started", sep="\n")
print(f"{len(jobs) - len(bad)} of {len(jobs)} jobs worked")
sys.exit(bool(bad))
P
