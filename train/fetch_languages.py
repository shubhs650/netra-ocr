# SPDX-License-Identifier: Apache-2.0
"""Downloads what the readers of other languages learn from: PDFs into DATA/pdfs, and texts into
DATA/text/languages, one paragraph a line.

    python train/fetch_languages.py                      what the two lists name
    python train/fetch_languages.py --update [SOURCE ..] looks for documents and books again

`train/data_sources/pdfs_languages.tsv` lists the PDFs, and `books_latin.tsv` the books. All of the
PDFs were first published in 2026, as in fetch_pdfs.py, and allow any use if their source is named:

- eu: proposals, judgments and acts from EUR-Lex, and publications of the EU that say in their own
  text that they are under CC BY 4.0 or the Commission's rules for reuse
- ema: what the European Medicines Agency says about new medicines, with their leaflets
- pmc: papers under CC BY or CC0
- zenodo: works under CC BY 4.0

A document of the EU exists in all its languages. Each language gets others, and a document that is
for tests in one language is for tests in all.

The texts are paragraphs of acts from EUR-Lex, sentences from Tatoeba, papers from PubMed Central, and
books from Project Gutenberg.
"""

import argparse
import bz2
import csv
import hashlib
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from fetch_pdfs import PDFS, YEAR, order, pick  # noqa: E402
from fetch_text import CATALOG, MIRROR, clean, one_line  # noqa: E402
from netra.languages import LANGUAGES  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "pdfs_languages.tsv"
BOOKS = SOURCES / "books_latin.tsv"
TEXT = DATA / "text" / "languages"
FIELDS = ("name", "source", "split", "language", "licence", "page", "url")
MOST_BYTES = 25_000_000

SPARQL = "https://publications.europa.eu/webapi/rdf/sparql"
EU_KINDS = {"PROP_ACT": 7, "JUDG": 4, "REG_IMPL": 3, "PUB_GEN": 18, "FACTSHEET": 8}
OWN_NOTICE = ("PUB_GEN", "FACTSHEET")  # these have to say themselves that they may be reused
NOTICE = re.compile(r"2011\s*/\s*833|licenses/by/4\.0|CC[\s-]*BY[\s-]*4\.0", re.I)
EMA_LIST = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"
EMA_FILE = "https://www.ema.europa.eu/{0}/documents/product-information/{1}-epar-product-information_{0}.pdf"
SENTENCES = "https://downloads.tatoeba.org/exports/per_language/{0}/{0}_sentences.tsv.bz2"
WAIT = {"zenodo": 1.5, "ema": 8.0}  # seconds between two downloads, one at a time


def row(name, source, language, licence, page, url, of=None):
    """`of` is what decides whether it is for tests."""
    split = "test" if order("split " + (of or name))[0] < 26 else "train"
    return dict(name=re.sub(r"[^\w.\-]", "_", name), source=source, split=split, language=language,
                licence=licence, page=page, url=url)


def query(text: str) -> list[dict]:
    data = urllib.parse.urlencode({"query": text}).encode()
    request = urllib.request.Request(SPARQL, data, {"User-Agent": "curl/8", "Accept": "text/csv"})
    for i in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as r:
                return list(csv.DictReader(io.StringIO(r.read().decode())))
        except OSError:
            time.sleep(3 * 2**i)
    return []


def eu_items(code: str, kinds, forms: str) -> list[dict]:
    """The files of this year's documents in one language: work, kind, file."""
    kinds = " ".join(f"rt:{k}" for k in kinds)
    return query(f"""
        PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
        PREFIX rt: <http://publications.europa.eu/resource/authority/resource-type/>
        PREFIX lang: <http://publications.europa.eu/resource/authority/language/>
        SELECT ?work ?kind (MIN(STR(?item)) AS ?file) (COUNT(?item) AS ?parts) WHERE {{
          VALUES ?kind {{ {kinds} }}
          ?work cdm:work_has_resource-type ?kind ; cdm:work_date_document ?day .
          FILTER(?day >= "{YEAR}-01-01"^^xsd:date && ?day < "{YEAR + 1}-01-01"^^xsd:date)
          ?text cdm:expression_belongs_to_work ?work ; cdm:expression_uses_language lang:{code} .
          ?form cdm:manifestation_manifests_expression ?text ; cdm:manifestation_type ?type .
          FILTER(REGEX(STR(?type), "^({forms})$"))
          ?item cdm:item_belongs_to_manifestation ?form .
        }} GROUP BY ?work ?kind ?form""")


def eu(language: str) -> list[dict]:
    rows = []
    items = eu_items(LANGUAGES[language].iso3, EU_KINDS, "pdf|pdfa2a|pdfx")
    for kind, count in EU_KINDS.items():
        works = {}
        for item in items:
            if item["kind"].endswith("/" + kind) and item["file"].endswith("DOC_1"):
                works.setdefault(item["work"].rsplit("/", 1)[1], item["file"])
        some = sorted(works, key=lambda w: order(f"{language} {w}"))[:count]
        rows += [row(f"eu-{w}-{language}", "eu", language, "CC BY 4.0 (EU reuse policy)" if kind != "JUDG" else "EUR-Lex reuse notice",
                     f"http://publications.europa.eu/resource/cellar/{w}", works[w], of=w) | {"kind": kind} for w in some]
    return rows


def ema(language: str, count: int = 5) -> list[dict]:
    if language in ("tr", "ca", "ga"):
        return []
    found = json.loads(get(EMA_LIST))["data"]
    new = [m for m in found if (m.get("marketing_authorisation_date") or "").endswith(str(YEAR)) and m["category"] == "Human"]
    names = sorted({m["medicine_url"].rsplit("/", 1)[1] for m in new}, key=lambda n: order(f"{language} {n}"))[:count]
    return [row(f"ema-{n}-{language}", "ema", language, "EMA: any use if it is named as the source",
                f"https://www.ema.europa.eu/en/medicines/human/EPAR/{n}", EMA_FILE.format(language, n), of=n) for n in names]


def pmc(language: str, count: int = 60, each: int = 6) -> list[dict]:
    code = {"de": "ger", "fr": "fre", "es": "spa", "pt": "por"}.get(language)
    if code is None:
        return []
    asked = f'(LICENSE:"CC BY" OR LICENSE:"CC0") AND HAS_PDF:y AND IN_EPMC:y AND LANG:{code} AND FIRST_PDATE:[{YEAR}-01-01 TO {YEAR}-12-31]'
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=lite&pageSize=1000&query="
    found = json.loads(get(url + urllib.parse.quote(asked)))["resultList"]["result"]
    journals, numbers = Counter(), []
    for p in sorted((p for p in found if "pmcid" in p), key=lambda p: order(p["pmcid"])):
        journals[p.get("journalTitle", "")] += 1
        if journals[p.get("journalTitle", "")] <= each:
            numbers.append(p["pmcid"])
    store = "https://pmc-oa-opendata.s3.amazonaws.com/"

    def look(number):
        try:
            about = json.loads(get(f"{store}{number}.1/{number}.1.json", tries=1))
        except OSError:
            return None
        if about["license_code"] not in ("CC BY", "CC0") or not about.get("pdf_url") or about["is_historical_ocr"]:
            return None
        return row(f"pmc-{number}", "pmc", language, about["license_code"], f"https://doi.org/{about['doi']}", f"{store}{number}.1/{number}.1.pdf")

    with ThreadPoolExecutor(8) as pool:
        return pick([r for r in pool.map(look, numbers) if r], count)


def zenodo(language: str, count: int = 26) -> list[dict]:
    code = LANGUAGES[language].iso3.lower()
    codes = {"nor": ("nor", "nob"), "hrv": ("hrv", "bos")}.get(code, (code,))
    found, authors = {}, Counter()
    for one in codes:
        for kind in ("publication", "presentation", "poster", "lesson"):
            asked = f"metadata.publication_date:[{YEAR}-01-01 TO {YEAR}-12-31] AND metadata.languages.id:{one}"
            asked += " AND metadata.rights.id:cc-by-4.0 AND files.types:pdf"
            url = f"https://zenodo.org/api/records?type={kind}&size=25&q=" + urllib.parse.quote(asked)
            for page in (1, 3) if kind == "publication" else (1,):
                hits = json.loads(get(f"{url}&page={page}"))["hits"]["hits"]
                time.sleep(3)
                for r in hits:
                    files = [f for f in r["files"] if f["key"].lower().endswith(".pdf")]
                    is_free = r["metadata"].get("license", {}).get("id") == "cc-by-4.0"
                    if len(files) != 1 or files[0]["size"] > 12_000_000 or not is_free or not r["created"].startswith(str(YEAR)):
                        continue
                    author = r["metadata"]["creators"][0]["name"]
                    authors[author] += 1
                    if authors[author] <= 2:
                        found[f"{r['id']}"] = row(f"zenodo-{r['id']}", "zenodo", language, "CC BY 4.0", f"https://doi.org/{r['doi']}", files[0]["links"]["self"])
    return pick(found.values(), count)


SOURCES_OF = {"eu": eu, "ema": ema, "pmc": pmc, "zenodo": zenodo}


def load(one: dict) -> str:
    """Downloads one PDF. Returns "there", "new" or why it isn't used."""
    path = PDFS / f"{one['name']}.pdf"
    if path.exists():
        return "there"
    for i in range(3):
        try:
            request = urllib.request.Request(one["url"], headers={"User-Agent": "curl/8", "Accept": "application/pdf, */*"})
            with urllib.request.urlopen(request, timeout=90) as r:
                data = r.read(MOST_BYTES + 1)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                return f"failed {e.code}"
            time.sleep(min(float(e.headers.get("Retry-After") or 20 * (i + 1)), 90))
        except OSError:
            time.sleep(3)
    else:
        return "failed"
    if not data.lstrip().startswith(b"%PDF") or len(data) > MOST_BYTES:
        return "not used"
    path.with_suffix(".part").write_bytes(data)
    path.with_suffix(".part").rename(path)
    return "new"


def says_free(one: dict) -> bool:
    """Whether a publication's own text allows any use."""
    import pypdfium2

    try:
        doc = pypdfium2.PdfDocument(PDFS / f"{one['name']}.pdf")
        pages = sorted({*range(min(6, len(doc))), *range(max(0, len(doc) - 3), len(doc))})
        return any(NOTICE.search(doc[i].get_textpage().get_text_bounded()) for i in pages)
    except pypdfium2.PdfiumError:
        return False


def download(rows: list[dict]) -> dict[str, str]:
    """One at a time where a site asks for that, and a few at a time elsewhere."""
    def slowly(some):
        out = {}
        for one in some:
            out[one["name"]] = load(one)
            if out[one["name"]] != "there":
                time.sleep(WAIT[one["source"]])
        return out

    rows = list({r["name"]: r for r in rows}.values())  # the list has some twice, and two threads can't write one file
    results = {}
    fast = sorted((r for r in rows if r["source"] not in WAIT), key=lambda r: order(r["name"]))
    with ThreadPoolExecutor(6) as pool, ThreadPoolExecutor(len(WAIT)) as slow:
        jobs = [slow.submit(slowly, [r for r in rows if r["source"] == source]) for source in WAIT]
        results.update(zip((r["name"] for r in fast), pool.map(load, fast)))
        for job in jobs:
            results.update(job.result())
    return results


PDFIUM = threading.Lock()  # it isn't for several threads at once
PRINTED = [x for x in LANGUAGES if x not in ("en", "la")]  # that people still write


def update(names):
    kept = []
    if LIST.exists():
        with open(LIST) as f:
            kept = [r for r in csv.DictReader(f, delimiter="\t") if r["source"] not in names]
    rows = []
    for name in names:
        jobs = 4 if name == "eu" else 1
        with ThreadPoolExecutor(jobs) as pool:
            for language, some in zip(PRINTED, pool.map(SOURCES_OF[name], PRINTED)):
                rows += some
                print(name, language, len(some), flush=True)
    PDFS.mkdir(parents=True, exist_ok=True)
    results = download(rows)
    print(Counter((r["source"], results[r["name"]]) for r in rows), flush=True)
    rows = [r for r in rows if results[r["name"]] in ("new", "there")]
    with ThreadPoolExecutor(1) as pool:  # PDFium isn't for several threads
        free = list(pool.map(lambda r: r.pop("kind", "") not in OWN_NOTICE or says_free(r), rows))
    rows = [r for r, is_free in zip(rows, free) if is_free]
    with open(LIST, "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(kept + rows, key=lambda r: r["name"]))
    print(Counter(r["language"] for r in rows))


def choose_books(most: int = 40):
    known = {r.split("\t")[0] for path in [*SOURCES.glob("scans*.tsv"), SOURCES / "books_languages.tsv"] for r in path.read_text().splitlines()}
    books = [b for b in csv.DictReader(io.StringIO(get(CATALOG).decode())) if b["Type"] == "Text" and b["Text#"] not in known]
    books.sort(key=lambda b: hashlib.sha256(b["Text#"].encode()).digest())
    rows = [["id", "language", "split", "title"]]
    for language in LANGUAGES:
        some = [b for b in books if b["Language"] == language][:most] if language != "en" else []
        for i, b in enumerate(some):
            rows.append([b["Text#"], language, "test" if i % 10 == 9 else "train", re.sub(r"\s+", " ", b["Title"])[:80]])
    BOOKS.write_text("\n".join("\t".join(r) for r in rows) + "\n")


# ---------------------------------------------------------------------------------------------
# Texts


def book(number: str) -> list[str]:
    try:
        raw = get(MIRROR.format(number)).decode("utf-8-sig", errors="replace").replace("\r", "")
    except OSError:
        return []
    found = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", raw, re.S)
    if found is None or "copyrighted project gutenberg" in raw.lower():
        return []
    parts = [clean(p) for p in re.split(r"\n\s*\n", found.group(1))]
    return [p for p in parts if len(p) > 20 and "gutenberg" not in p.lower()][15:1000]


def acts(language: str, count: int = 60) -> list[tuple[str, list[str]]]:
    """Paragraphs of acts and of judgments, by their number."""
    if language in ("tr", "ca", "no", "is", "la"):
        return []
    items = eu_items(LANGUAGES[language].iso3, ("REG_IMPL", "CONS_TEXT", "JUDG", "NOTICE"), "xhtml")
    works = {i["work"].rsplit("/", 1)[1]: i["file"] for i in items if i["file"].endswith("DOC_1")}
    some = sorted(works, key=lambda w: order(f"text {language} {w}"))[:count]

    def paragraphs(work):
        try:
            raw = get(works[work], tries=2).decode("utf-8", errors="replace")
        except OSError:
            return work, []
        import html

        raw = re.sub(r"(?s)<(head|script|style)\b.*?</\1>", " ", raw)
        parts = [one_line(html.unescape(re.sub(r"<[^>]+>", "", p))) for p in re.findall(r"(?s)<p\b[^>]*>(.*?)</p>", raw)]
        return work, [p for p in parts if len(p) > 12][:400]

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(paragraphs, some))


def sentences(language: str, most: int = 120_000) -> list[str]:
    code = LANGUAGES[language].iso3.lower()
    out = []
    for one in {"nor": ("nob",), "hrv": ("hrv", "bos")}.get(code, (code,)):
        try:
            raw = bz2.decompress(get(SENTENCES.format(one))).decode()
        except OSError:
            continue
        out += [line.split("\t")[2] for line in raw.splitlines() if line.count("\t") >= 2]
    return sorted(set(out), key=order)[:most]


def papers(language: str, rows: list[dict]) -> list[tuple[str, list[str]]]:
    def paper(one):
        try:
            root = ET.fromstring(get(one["url"].removesuffix(".pdf") + ".xml", tries=2))
        except (OSError, ET.ParseError):
            return one["split"], []
        body = root.find("body")
        parts = [] if body is None else [one_line("".join(e.itertext())) for tag in ("p", "title") for e in body.iter(tag)]
        return one["split"], [p for p in parts if len(p) > 12]

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(paper, [r for r in rows if r["source"] == "pmc" and r["language"] == language]))


def printed(one: dict, most: int = 40) -> list[str]:
    """Paragraphs from a PDF, by its own order of the text. Words that a line's end splits are left out, since
    nobody can tell here whether they have a hyphen of their own."""
    import pypdfium2

    path, parts, last = PDFS / f"{one['name']}.pdf", [], ""
    try:
        doc = pypdfium2.PdfDocument(path)
        pages = [doc[i].get_textpage().get_text_bounded() for i in range(min(most, len(doc)))]
    except (pypdfium2.PdfiumError, FileNotFoundError):
        return []
    for line in "\n".join(pages).replace("\r", "").split("\n"):
        line, is_cut = one_line(line), "\ufffe" in line or "\x02" in line or line.rstrip().endswith("-")
        if is_cut:
            line = line.rsplit(" ", 1)[0] if " " in line else ""
        last = f"{last} {line}".strip()
        if len(last) > 300 or is_cut or line.endswith((".", ":", ";")):
            # Not tables, lists of names, and what fonts with wrong characters give.
            letters = sum(c.isalpha() for c in last)
            if len(last) > 40 and letters > 0.7 * len(last.replace(" ", "")):
                parts.append(last)
            last = ""
    return parts


def texts(language: str, rows: list[dict]) -> str:
    """Writes SPLIT-KIND-LANGUAGE.txt for each kind of text that there is."""
    out: dict[tuple[str, str], list[str]] = {}
    with open(BOOKS) as f:
        books = [b for b in csv.DictReader(f, delimiter="\t") if b["language"] == language]
    with ThreadPoolExecutor(2) as pool:
        for b, parts in zip(books, pool.map(lambda b: book(b["id"]), books)):
            out.setdefault((b["split"], "books"), []).extend(parts)
    for work, parts in acts(language):
        split = "test" if order("split " + work)[0] < 26 else "train"
        out.setdefault((split, "acts"), []).extend(parts)
    for sentence in sentences(language):
        out.setdefault(("test" if order("split " + sentence)[0] < 13 else "train", "sentences"), []).append(one_line(sentence))
    for split, parts in papers(language, rows):
        out.setdefault((split, "papers"), []).extend(parts)
    for one in rows:
        if one["language"] == language:
            with PDFIUM:
                out.setdefault((one["split"], "pdfs"), []).extend(printed(one))
    about = []
    for (split, kind), parts in sorted(out.items()):
        parts = list(dict.fromkeys(parts))
        if parts:
            (TEXT / f"{split}-{kind}-{language}.txt").write_text("\n".join(parts) + "\n")
            about.append(f"{split}-{kind} {sum(map(len, parts)) / 1e6:.1f} M")
    return f"{language}: " + ", ".join(about)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update", nargs="*", choices=[*SOURCES_OF, "books"], help="the sources to look through, or all")
    p.add_argument("--only", choices=("pdfs", "texts"))
    p.add_argument("--languages", nargs="*", default=[x for x in LANGUAGES if x != "en"], help="for the texts")
    a = p.parse_args()
    if a.update is not None:
        names = a.update or [*SOURCES_OF, "books"]
        if "books" in names:
            choose_books()
        if set(names) - {"books"}:
            update([n for n in names if n != "books"])
    rows = []
    if LIST.exists():
        with open(LIST) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    if a.only != "texts" and a.update is None:
        PDFS.mkdir(parents=True, exist_ok=True)
        print(Counter(download(rows).values()))
    if a.only != "pdfs":
        TEXT.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(3) as pool:
            for about in pool.map(lambda language: texts(language, rows), a.languages):
                print(about, flush=True)


if __name__ == "__main__":
    main()
