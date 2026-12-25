#!/usr/bin/env bash
# usage: train/run_all.sh [full | small]
#
# Trains all networks from nothing: downloads the fonts and texts, makes the data, trains, and
# measures the result. First come the line finder and the readers of English, and then, from these, the
# readers of the other languages in Latin letters and of Hindi. Run the same command again after a stop, and
# it goes on where it was.
#
#   full    for a computer with a GPU: about 12 million lines, each seen about 4 times
#   small   for 4 CPU cores and a night
#
# Everything it makes is in ../netra-data, or where NETRA_DATA points. The models end up in
# models/, where the engine looks for them.
set -euo pipefail
cd "$(dirname "$0")/.."
size=${1:-full}
data=${NETRA_DATA:-../netra-data}
cores=$(nproc)
case $size in
  full)  shards=3000; pages=20000; rounds=4; makers=$((cores > 3 ? cores - 2 : 1))
         reader=(--steps 120000 --columns 163840 --rate 4e-3 --every 5000)
         finder=(--steps 40000 --batch 24 --every 2000)
         again=(--steps 40000 --rate 1.6e-3); finder_again=(--steps 8000 --rate 1.2e-3) ;;
  small) shards=300; pages=4000; rounds=1; makers=1
         reader=(--steps 40000 --every 2000)
         finder=(--steps 12000)
         again=(--steps 12000 --rate 1.2e-3); finder_again=(--steps 2400 --rate 1.2e-3) ;;
  *) echo "usage: train/run_all.sh [full | small]" >&2; exit 2 ;;
esac

python -c "import torch, cv2, numba, PIL, fontTools" 2>/dev/null ||
  { echo "Install what train/requirements.txt says first." >&2; exit 1; }
python -c "import torch; print('GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'none, using the CPU')"

[ -f "$data/fonts.done" ] || { python train/fetch_fonts.py && touch "$data/fonts.done"; }
[ -f "$data/text.done" ] || { python train/fetch_text.py && touch "$data/text.done"; }
[ -f "$data/scans.done" ] || { python train/fetch_scans.py && touch "$data/scans.done"; }
[ -f "$data/pdfs.done" ] || { python train/fetch_pdfs.py && touch "$data/pdfs.done"; }

python train/make_lines.py --name val-clean --split test --level 0 --shards 1 --workers 1
python train/make_lines.py --name val-mixed --split test --shards 1 --workers 1
python train/make_pages.py --name val --split test --pages 60 --workers "$makers"
python train/make_pages.py --name train --pages "$pages" --workers "$makers"
# Narrow columns, two book pages in one image, and old print with wide spaces after full stops.
first=0
for some in book:800 index:500 lexicon:500 spread:400; do
  python train/make_pages.py --name columns --kind "${some%:*}" --first $first --pages "${some#*:}" --workers "$makers"
  first=$((first + ${some#*:}))
done
# Charts and ruled tables, whose rules aren't text.
python train/make_pages.py --name charts --kind charts --pages 800 --workers "$makers"
# Small images with a title, a cell or a number, and lines with only a few characters.
python train/make_pages.py --name made --pages 3000 --blocks 20 --workers "$makers"
python train/make_pages.py --name letters --pages 1200 --blocks 30 --letters --workers "$makers"
python train/make_pages.py --name made-val --split test --pages 100 --blocks 12 --workers "$makers"
python train/make_lines.py --name short --short 1 --shards 24 --workers "$makers"
python train/make_lines.py --name short-test --split test --short 1 --shards 1 --workers 1

# Real lines and pages. The models in models/ check their text, so they come from an earlier run.
if [ ! -f "$data/real.done" ]; then
  [ -d "$data/guide" ] || cp -r models "$data/guide"
  python train/make_scan_lines.py --models "$data/guide" --workers "$cores"
  for round in $(seq 0 $((rounds - 1))); do
    python train/make_pdf_lines.py --reader "$data/guide/reader.ntr" --workers "$cores" --round "$round"
  done
  python train/make_pdf_lines.py --reader "$data/guide/reader.ntr" --workers "$cores" --split test
  for split in train test; do
    python train/make_pdf_lines.py --reader "$data/guide/reader.ntr" --workers "$cores" --split $split --short
  done
  python train/make_pdf_pages.py --models "$data/guide" --workers "$cores" --name pdf --each 8
  python train/make_pdf_pages.py --models "$data/guide" --workers "$cores" --name pdf --each 3 --blocks 20
  python train/make_pdf_pages.py --models "$data/guide" --workers "$cores" --name pdf-letters --each 2 --blocks 30 --letters
  python train/make_pdf_pages.py --models "$data/guide" --workers "$cores" --name pdf-val --split test --each 1
  python train/make_pdf_pages.py --models "$data/guide" --workers "$cores" --name pdf-val --split test --each 1 --blocks 12
  touch "$data/real.done"
fi

# Lines are made while the reader learns. It takes the shards that it has used least.
mkdir -p "$data/logs"
python train/make_lines.py --name train --shards "$shards" --workers "$makers" >"$data/logs/lines.log" 2>&1 &
lines=$!
trap 'kill $lines 2>/dev/null || true' EXIT
until [ "$(ls "$data"/lines/train/*.npz 2>/dev/null | wc -l)" -ge 24 ]; do
  kill -0 $lines 2>/dev/null || { cat "$data/logs/lines.log" >&2; exit 1; }
  sleep 5
done

# Each model learns in two rounds, and the average of both is better than either.
finder+=(--data train,pdf,columns,pdf,charts --blocks made,pdf,letters,pdf-letters --check val pdf-val --check-blocks made-val pdf-val)
python train/train_finder.py --run "$size-finder-1" "${finder[@]}"
python train/train_finder.py --run "$size-finder-2" "${finder[@]}" --start "$size-finder-1" --seed 100003 "${finder_again[@]}"
python train/average.py --run "$size-finder" --of "$size-finder-1" "$size-finder-2"

reader+=(--short 2 --check val-clean val-mixed real-test pdf-test short-test pdf-short-test)
fast=(--arch "${ARCH:-tall}" --real 2 --modern 3)
python train/train_reader.py --run "$size-reader-1" "${reader[@]}" "${fast[@]}"
python train/train_reader.py --run "$size-reader-2" "${reader[@]}" "${fast[@]}" --start "$size-reader-1" --seed 100003 "${again[@]}"
python train/average.py --run "$size-reader" --of "$size-reader-1" "$size-reader-2"
# The larger one, which reads doubtful lines again.
careful=(--arch large --real 2 --modern 2)
python train/train_reader.py --run "$size-careful-1" "${reader[@]}" "${careful[@]}"
python train/train_reader.py --run "$size-careful-2" "${reader[@]}" "${careful[@]}" --start "$size-careful-1" --seed 100003 "${again[@]}"
python train/average.py --run "$size-careful" --of "$size-careful-1" "$size-careful-2"

# The engine runs most layers with 8-bit weights. The runs' own folders keep the floats.
python train/quantize.py --finder "$data/runs/$size-finder/finder.ntr" \
  --reader "$data/runs/$size-reader/reader.ntr" \
  --careful "$data/runs/$size-careful/reader.ntr" --out models --workers "$cores"
python train/evaluate.py lines --finder models/finder.ntr --reader models/reader.ntr
python train/evaluate.py pages --finder models/finder.ntr --reader models/reader.ntr

# The other languages in Latin letters: 25 of today, and Latin itself.
[ -f "$data/languages.done" ] || { python train/fetch_languages.py && touch "$data/languages.done"; }
mkdir -p models/latin
python train/make_languages.py models/latin/languages.nli
python train/make_language.py models/latin/language.nlm --languages --nodes 1200000 --workers "$cores"
python train/make_lines.py --name latin-val --languages --split test --shards 1 --workers 1
python train/make_lines.py --name latin --languages --shards "$shards" --workers "$makers"
if [ ! -f "$data/latin-pdf.done" ]; then
  for round in $(seq 0 $((rounds - 1))); do
    python train/make_pdf_lines.py --languages --workers "$cores" --round "$round"
  done
  python train/make_pdf_lines.py --languages --workers "$cores" --split test
  python train/make_pdf_lines.py --languages --workers "$cores" --short
  touch "$data/latin-pdf.done"
fi
latin=(--languages 2 --data latin --real 1 --modern 1 --short 1 --check latin-val latin-pdf-test val-clean real-test pdf-test)
python train/train_reader.py --run "$size-latin" --arch "${ARCH:-tall}" --start "$size-reader" "${latin[@]}" "${again[@]}"
python train/train_reader.py --run "$size-latin-careful" --arch large --start "$size-careful" "${latin[@]}" "${again[@]}"
python train/quantize.py --lines latin latin-pdf real --reader "$data/runs/$size-latin/reader.ntr" \
  --careful "$data/runs/$size-latin-careful/reader.ntr" --out models/latin --workers "$cores"
python train/read_languages.py --program build/netra

# Hindi and Marathi
if [ ! -f "$data/devanagari.done" ]; then
  python train/fetch_fonts.py --hindi
  python train/fetch_hindi.py
  python train/fetch_hindi.py --marathi
  touch "$data/devanagari.done"
fi
mkdir -p models/devanagari
python train/make_language.py models/devanagari/language.nlm --hindi --nodes 550000 --workers "$cores"
for language in hindi marathi; do
  python train/make_lines.py --name "$language-val" "--$language" --split test --shards 1 --workers 1
  python train/make_lines.py --name "$language" "--$language" --shards "$shards" --workers "$makers"
  if [ ! -f "$data/$language-pdf.done" ]; then
    for round in $(seq 0 $((rounds - 1))); do
      python train/make_pdf_lines.py "--$language" --workers "$cores" --round "$round"
    done
    python train/make_pdf_lines.py "--$language" --workers "$cores" --split test
    touch "$data/$language-pdf.done"
  fi
done
# The first reader finds the lines of old books, and the others learn from them too.
hindi=(--hindi --data hindi --marathi 1 --check marathi-pdf-test marathi-val hindi-real-test hindi-val hindi-pdf-test val-clean)
quantize_hindi() {
  python train/quantize.py --lines hindi hindi-pdf marathi marathi-pdf --reader "$data/runs/$1/reader.ntr" "${@:2}" \
    --out models/devanagari --workers "$cores"
}
python train/train_reader.py --run "$size-hindi-1" --arch "${ARCH:-tall}" --start "$size-reader" "${hindi[@]}" --modern 2 "${again[@]}"
quantize_hindi "$size-hindi-1"
python train/make_scan_lines.py --hindi --models models --workers "$cores"
python train/make_scan_lines.py --marathi --models models --workers "$cores"
hindi+=(--real 2 --modern 1 --seed 100003)
python train/train_reader.py --run "$size-hindi" --arch "${ARCH:-tall}" --start "$size-hindi-1" "${hindi[@]}" "${again[@]}"
python train/train_reader.py --run "$size-hindi-careful" --arch large --start "$size-careful" "${hindi[@]}" "${again[@]}"
quantize_hindi "$size-hindi" --careful "$data/runs/$size-hindi-careful/reader.ntr"
python train/read_hindi.py --program build/netra
python train/read_hindi.py --program build/netra --language mr
echo "Done. The new models are in models/."
