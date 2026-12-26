#!/usr/bin/env bash
# usage: benchmark/setup.sh
#
# Installs the rival engines and the official scorers, each in its own folder under
# $NETRA_BENCH_HOME (default ~/netra-bench). Nothing goes into the repository. Safe to run again.
# Then run benchmark/data.py.
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
home="${NETRA_BENCH_HOME:-$HOME/netra-bench}"
mkdir -p "$home/src" "$home/models"
cd "$home"

command -v uv >/dev/null || { echo "setup: this needs uv, from https://docs.astral.sh/uv/" >&2; exit 2; }

environment() { # NAME PACKAGE...
  local name=$1; shift
  [ -f "venv-$name/.ready" ] && return
  rm -rf "venv-$name"
  uv venv -q --python 3.12 "venv-$name"
  uv pip install -q --python "venv-$name/bin/python" "$@"
  touch "venv-$name/.ready"
}

fetch() { # URL FILE    Waits when the host says that there were too many requests.
  local try
  [ -s "$2" ] && return
  mkdir -p "$(dirname "$2")"
  for try in 1 2 3 4 5 6; do
    curl -fsSL --retry 2 -o "$2.part" "$1" && { mv "$2.part" "$2"; return; }
    sleep $((try * 15))
  done
  echo "setup: could not download $1" >&2
  return 1
}

check() { # SHA256 FILE
  echo "$1  $2" | sha256sum -c --quiet -
}

environment score pyarrow pandas numpy pillow pypdfium2 rapidfuzz levenshtein beautifulsoup4 lxml \
  html5lib fuzzysearch tqdm playwright==1.63.0 pylatexenc jiwer==4.0.0 &
environment indra indra-ocr==1.3.1 onnxruntime==1.32.0 &
environment rapid rapidocr==3.10.1 onnxruntime==1.32.0 openvino==2026.5.1 &
environment ocria1 liteparse==2.22.0 &
environment ocria15 liteparse==2.26.0 &
environment parse parse-bench==2.4.0 pillow pypdfium2 &
for job in $(jobs -p); do wait "$job"; done

# The olmOCR-bench tests, without the package's large dependencies.
[ -d venv-score/lib/python3.12/site-packages/olmocr ] ||
  uv pip install -q --python venv-score/bin/python --no-deps olmocr==0.4.27

# Tesseract 5.5.6 from conda-forge, with the fast (integer) and best (float) English models, and
# the languages of the old books.
if [ ! -x tesseract/bin/tesseract ]; then
  fetch https://api.anaconda.org/download/conda-forge/micromamba/2.10.0/linux-64/micromamba-2.10.0-1.tar.bz2 \
    src/micromamba.tar.bz2
  tar -xjf src/micromamba.tar.bz2 -C src bin/micromamba
  src/bin/micromamba create -y -q -r "$home/src/mamba" -p "$home/tesseract" -c conda-forge tesseract=5.5.6
fi
raw=https://raw.githubusercontent.com
for language in eng deu fra lat; do
  fetch "$raw/tesseract-ocr/tessdata_fast/main/$language.traineddata" "models/tessdata-fast/$language.traineddata"
done
fetch "$raw/tesseract-ocr/tessdata_best/main/eng.traineddata" models/tessdata-best/eng.traineddata
check 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2 models/tessdata-fast/eng.traineddata
check 8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba models/tessdata-best/eng.traineddata

# OCRia-nano: LiteParse 2.22 runs version 1.0, and later releases only run 1.5.
ocria() { # VENV TAG FILE...
  local venv=$1 tag=$2 file; shift 2
  [ -f "models/$venv/.ready" ] && return
  for file in LICENSE config.json det.meta.json det.onnx router.onnx tablenet.onnx rec_cjk.charset.json \
    rec_cjk.onnx rec_latin.charset.json rec_latin.onnx rec_latin.u8.onnx rec_rtl.charset.json \
    rec_rtl.meta.json rec_rtl.onnx rec_world.charset.json rec_world.onnx "$@"; do
    fetch "https://huggingface.co/llamaindex/OCRia-nano/resolve/$tag/$file" "src/ocria-$tag/$file"
  done
  LITEPARSE_MODEL_DIR="$home/models/$venv" "venv-$venv/bin/lit" models pull ocria-nano --from "src/ocria-$tag"
  touch "models/$venv/.ready"
}
ocria ocria1 v1.0.1 tablenet.bin
ocria ocria15 v1.5.2 rec_cjk.meta.json rec_cjk.u8.onnx rec_latin.meta.json rec_rtl.u8.onnx \
  rec_world.meta.json rec_world.u8.onnx tablenet_axial.bin

# The official scorers. They are used as they are, so our numbers compare with published ones.
scorer() { # FOLDER URL
  [ -d "src/$1" ] && return
  fetch "$2" "src/$1.tar.gz"
  mkdir "src/$1.part"
  tar -xzf "src/$1.tar.gz" -C "src/$1.part" --strip-components 1
  mv "src/$1.part" "src/$1"
}
scorer bhl-ocr-eval https://github.com/finebooks/bhl-ocr-eval/archive/4dccad5da5e3ccae92d0b6cb717d26f0e3bc8dcb.tar.gz
scorer OmniDocBench https://github.com/opendatalab/OmniDocBench/archive/59b103c4b47d3a01fada83491585d6512a40c0bc.tar.gz

# The first run of these two downloads their models.
venv-indra/bin/python -c 'import indra_ocr; [indra_ocr.load(variant=v) for v in ("tiny", "default")]'
venv-rapid/bin/python "$here/worker.py" --download
echo "setup: ready in $home"
