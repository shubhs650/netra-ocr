# SPDX-License-Identifier: Apache-2.0
#
# The part of `ocr` that reads all PDFs of a folder. `ocr` sets $cores, $format, $again, and the
# $options that each file gets.
#
# OUTPUT/.netra keeps a table with the pages of each file that was read, and OUTPUT/report.csv is
# all of them. A file is done if its output and its table are newer than itself.

# Files of at least this size are read one by one on all cores. Of the others, each core reads one.
readonly LARGE=5000000

read_folder() {
  local from=${1%/} to=${2%/} ending file part running=0 large
  [ -n "$from" ] || from=/
  mkdir -p "$to/.netra" || exit 1
  exec 9>"$to/.netra/lock"
  flock -n 9 || { echo "ocr: another run is writing to $to" >&2; exit 1; }
  case $format in
    text | body) ending=txt ;; markdown | md) ending=md ;; word | docx) ending=docx ;;
    *) ending=$format ;;
  esac
  [ "$format" != pdf ] || [ ! "$from" -ef "$to" ] ||
    wrong "the new PDFs need another folder than the old ones"
  # What a run that was killed has left.
  find "$to" -name "*.$ending.*.part" -delete

  local files=() todo=() sizes=() size
  while IFS= read -r -d '' file; do
    size=${file%%$'\t'*} file=${file#*$'\t'}
    files+=("$file")
    if [ $again = yes ] || ! is_done "$from/$file"; then
      todo+=("$file") sizes+=("$size")
    fi
  done < <(cd "$from" && find . -path "$(inside "$to")" -prune -o -type f -iname '*.pdf' \
    -printf '%s\t%P\0' | sort -z -k 2)
  [ ${#files[@]} -gt 0 ] || { echo "ocr: there is no PDF in $from" >&2; exit 1; }
  local before=$((${#files[@]} - ${#todo[@]})) i count=0
  [ $before = 0 ] || echo "ocr: $before of ${#files[@]} files are done already" >&2

  # Files that are being read are finished first, and a second signal stops at once.
  stopping=no
  trap 'stopping=yes; trap - INT TERM; echo "ocr: finishing the files that are being read" >&2' INT TERM
  for large in yes no; do
    for i in "${!todo[@]}"; do
      [ $stopping = no ] || break 2
      if [ $large = yes ]; then
        [ "${sizes[i]}" -ge $LARGE ] || continue
        read_one "${todo[i]}" "$cores"
      else
        [ "${sizes[i]}" -lt $LARGE ] || continue
        if [ $running = "$cores" ]; then wait -n || true; else running=$((running + 1)); fi
        read_one "${todo[i]}" 1 &
      fi
      count=$((count + 1))
      [ ! -t 2 ] || printf '\rocr: file %d of %d ' $((before + count)) ${#files[@]} >&2
    done
  done
  while [ -n "$(jobs -rp)" ]; do wait -n || true; done
  [ ! -t 2 ] || printf '\r\e[K' >&2
  if [ $stopping = yes ]; then
    echo "ocr: stopped. The same command goes on from here" >&2
    exit 130
  fi

  local tables=() failed=0
  for file in "${files[@]}"; do
    tables+=("$to/.netra/$file.csv")
    [ -e "$(target "$file")" ] || failed=$((failed + 1))
  done
  {
    echo "file,page,source,words,quality,error"
    printf '%s\0' "${tables[@]}" | xargs -0 awk 'FNR > 1'
  } >"$to/report.csv"
  # The last column says why a page failed, and is empty for all others.
  local pages doubtful broken
  pages=$(($(wc -l <"$to/report.csv") - 1 - failed))
  doubtful=$(grep -cE ',ocr,[0-9]+,0\.[0-8][0-9]*,$' "$to/report.csv" || true)
  broken=$(($(grep -cE ',[0-9]*,,[0-9]*,,.+$' "$to/report.csv" || true) - failed))
  echo "ocr: read $(some $((${#files[@]} - failed)) file) with $(some $pages page) into $to" >&2
  [ "$doubtful" = 0 ] ||
    echo "ocr: look at $(some "$doubtful" page) with a quality below 0.9 in report.csv" >&2
  [ $broken = 0 ] || echo "ocr: $(some $broken page) failed, and report.csv says why" >&2
  [ $failed = 0 ] || echo "ocr: $(some $failed file) failed, and report.csv says why" >&2
  [ $((broken + failed)) = 0 ] || exit 3
  exit 0
}

# The path of OUTPUT seen from the folder that is read, or one that no file has.
inside() {
  local path
  path=$(realpath --relative-to="$from" "$1")
  case $path in .. | ../* | .) echo "./.netra" ;; *) echo "./$path" ;; esac
}

some() { if [ "$1" = 1 ]; then echo "1 $2"; else echo "$1 $2s"; fi; }

target() { echo "$to/${1%.pdf}.$ending"; }

is_done() {
  local name=${1#"$from/"}
  local target="$to/${name%.pdf}.$ending"
  [ "$target" -nt "$1" ] && [ "$to/.netra/$name.csv" -nt "$1" ]
}

read_one() {
  local file=$1 table="$to/.netra/$1.csv" target said status=0
  target=$(target "$file")
  mkdir -p "${target%/*}" "${table%/*}"
  rm -f "$table"
  said=$("$root/ocr" "$from/$file" --output "$target" --report "$table" --name "$file" \
    --cores "$2" "${options[@]}" 2>&1 >/dev/null 9>&-) || status=$?
  if [ $status -gt 128 ]; then
    rm -f "$table" # stopped by a signal
  elif [ $status != 0 ] && [ $status != 3 ]; then
    rm -f "$target"
    said=${said##*$'\n'}
    said=${said#*: }
    printf 'file,page,source,words,quality,error\n%s,,,,,%s\n' "$(quoted "$file")" \
      "$(quoted "$said")" >"$table"
    echo "ocr: $file: $said" >&2
  fi
}

quoted() { echo "\"${1//\"/\"\"}\""; }
