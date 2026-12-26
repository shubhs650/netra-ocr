# The test programs in tests/, and the arguments of each, for the scripts that run them.
tests=(parity malformed pipe reading odd_pages jpeg deflate pdf documents structure formula)
arguments() {
  case $1 in
    pipe) echo build/tests ;;
    reading) echo tests/fixtures/reading.txt ;;
    odd_pages) echo tests/fixtures/models ;;
    jpeg) echo tests/fixtures/jpeg ;;
    deflate) ;;
    pdf) echo build/tests/searchable ;;
    documents) echo build/tests ;;
    structure) echo models/structure.ntr tests/fixtures/structure.z ;;
    formula) echo tests/fixtures/formula/*.ntr ;;
    *) echo tests/fixtures/*.ntr ;;
  esac
}
