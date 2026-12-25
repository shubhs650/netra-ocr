#!/usr/bin/env bash
# usage: tools/windows.sh VERSION
#
# Packs what someone needs to read PDFs on Windows into build/netra-ocr-VERSION-x86_64-windows.zip:
# ocr.exe, the engine for both kinds of CPU, the models, and the page source with its own Python and
# PDFium, so that nothing has to be installed. It runs on Linux, and needs
#
#     rustup target add x86_64-pc-windows-gnu
#     apt-get install gcc-mingw-w64-x86-64 zip unzip
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# = 1 ] || { sed -n '2s/^# //p' "$0" >&2; exit 2; }

python=python-3.14.11-embed-amd64.zip
pdfium=pypdfium2-5.16.0-py3-none-win_amd64.whl
downloads=build/downloads
mkdir -p "$downloads"
fetch() {
  [ -e "$downloads/$1" ] || curl -fsSL -o "$downloads/$1.part" "$3/$1"
  [ -e "$downloads/$1" ] || mv "$downloads/$1.part" "$downloads/$1"
  echo "$2  $downloads/$1" | sha256sum -c - >&2
}
fetch "$python" 52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964 \
  https://www.python.org/ftp/python/3.14.11
fetch "$pdfium" 20b6c37a2e88c2f8a446f4c64fa782fb55851202026bff743583be7ea7be47dc \
  https://files.pythonhosted.org/packages/9d/52/65bdecbc4f7114ec841e10d919226f2e159aee0437ca8f0453d3292389ab

name=netra-ocr-$1-x86_64-windows
to=build/$name
rm -rf "$to" "$to.zip"
mkdir -p "$to/engine" "$to/docs" "$to/licenses" "$to/python"
tools/rustc-build.sh --windows --kernel avx2 "$to/engine/netra.exe" programs/netra.rs &
avx2=$!
tools/rustc-build.sh --windows --kernel wide "$to/engine/netra-wide.exe" programs/netra.rs &
wide=$!
# This one has to start on any CPU, to say what is missing.
rustc --edition 2024 -O -C panic=abort -C strip=symbols -D warnings --target x86_64-pc-windows-gnu \
  -o "$to/ocr.exe" windows/launcher.rs
wait $avx2
wait $wide

# Only the parts of Python that are used. The others would be more to check for security.
unpack() { unzip -q -o "$downloads/$1" -d "$to/$2" "${@:3}" </dev/null; }
unpack "$python" python python.exe python314.dll python314.zip LICENSE.txt vcruntime140.dll \
  vcruntime140_1.dll libffi-8.dll _ctypes.pyd
printf '%s\r\n' python314.zip . '..\page-source' >"$to/python/python314._pth"
unpack "$pdfium" python pypdfium2_raw/pdfium.dll

mkdir "$to/windows"
cp windows/ocr.py "$to/windows/"
cp -r models page-source LICENSE README.md DATA_LICENSES.md "$to/"
rm -rf "$to/page-source/"{__pycache__,folder.sh,page_source.py}
cp docs/MODEL_CARD.md docs/BENCHMARK.md docs/OUTPUT.md docs/PIPE.md "$to/docs/"
git rev-parse HEAD >"$to/COMMIT"

mv "$to/python/LICENSE.txt" "$to/licenses/python.txt"
unpack "$pdfium" licenses '*/licenses/*' -x '*/android/*' '*_musl/*' '*/v8_xfa/*'
mv "$to/licenses/${pdfium%%-py3*}.dist-info/licenses" "$to/licenses/pdfium"
rmdir "$to/licenses/${pdfium%%-py3*}.dist-info"
cp "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" "$to/licenses/rust.html"
cp /usr/share/doc/mingw-w64-common/copyright "$to/licenses/mingw-w64.txt"
cat >"$to/licenses/README.md" <<'END'
Our own code and models are under the license in the folder above. This folder has the licenses of
what comes with them: PDFium and the Python package pypdfium2 it is from, Python, and the parts of
Rust's standard library and of mingw-w64 that are in the programs.
END

# The same commit gives the same archive.
find "$to" -exec touch -d "@$(git log -1 --format=%ct)" {} +
(cd build && find "$name" -type f | LC_ALL=C sort | TZ=UTC zip -q -X -9 "$name.zip" -@)
rm -rf "$to"
(cd build && sha256sum "$name.zip")
