# SPDX-License-Identifier: Apache-2.0
"""Downloads the LaTeX sources of papers, for formulas: DATA/tex/NAME.src as arXiv gives it (a tar file
or one .tex file, packed with gzip), and the XML of papers from PubMed Central with their tex-math in
DATA/xml/NAME.xml.

    python train/fetch_formulas.py --update [arxiv] [pmc]
                                    looks for papers again, about an hour for arXiv
    python train/fetch_formulas.py  downloads what train/data_sources/formulas_2026.tsv lists, one paper
                                    every 3 seconds from arXiv, as it asks

All of them were first published in 2026, after the public benchmarks were made, and all of them allow
any use: arXiv papers under CC BY 4.0 or CC0, and PubMed Central papers under CC BY or CC0. A paper that
pdfs_2026.tsv has too keeps its split there, since both use the same rule.
"""

import argparse
import csv
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from fetch_pdfs import order, pick, row  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "formulas_2026.tsv"
TEX = DATA / "tex"
XML = DATA / "xml"
YEAR = 2026
FIELDS = ("name", "source", "split", "licence", "page", "url", "field")
ALLOWED = {"http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
           "http://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0"}
# The sets of arXiv, and how many papers to take of each. Those with the most formulas come first.
SETS = {"math": 1400, "physics": 1500, "cs": 900, "stat": 250, "eess": 200, "q-fin": 100, "econ": 60, "q-bio": 90}
DAYS = (2, 9, 16, 23)
MOST_BYTES = 40_000_000
OAI = "https://oaipmh.arxiv.org/oai?verb=ListRecords"


def ask(url: str) -> str:
    """One answer of arXiv's OAI-PMH, which may ask to come back later."""
    for _ in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            time.sleep(int(e.headers.get("Retry-After") or 30))
        except OSError:
            time.sleep(30)
    raise OSError(url)


def arxiv() -> list[dict]:
    """Papers of 2026 from some days of each month, at most SETS of each, spread over their fields."""
    found: dict[str, dict[str, dict]] = defaultdict(dict)
    for month in range(1, 13):
        for day in DAYS:
            for field in SETS:
                # Each day's answer is kept, so that a stop costs only the day that was being read.
                saved = TEX / "oai" / f"{YEAR}-{month:02}-{day:02}-{field}.json"
                if saved.exists():
                    found[field] |= json.loads(saved.read_text())
                    continue
                day_found = {}
                url = f"{OAI}&metadataPrefix=arXiv&from={YEAR}-{month:02}-{day:02}&until={YEAR}-{month:02}-{day:02}&set={field}"
                while url:
                    try:
                        text = ask(url)
                    except OSError as e:
                        print(f"{field} {month}-{day}: {e}", flush=True)
                        break
                    time.sleep(3)  # as arXiv asks
                    for record in text.split("<record>")[1:]:
                        number = re.search(r"<id>(\d{4}\.\d{5})</id>", record)
                        licence = re.search(r"<license>([^<]*)", record)
                        kinds = re.search(r"<categories>([^<]*)", record)
                        if not (number and licence and kinds) or licence[1] not in ALLOWED:
                            continue
                        if not number[1].startswith(str(YEAR)[2:]):
                            continue
                        one = row(f"arxiv-{number[1]}", "arxiv", ALLOWED[licence[1]], f"https://arxiv.org/abs/{number[1]}",
                                  f"https://arxiv.org/e-print/{number[1]}")
                        one["field"] = kinds[1].split()[0]
                        day_found[one["name"]] = one
                    token = re.search(r"<resumptionToken[^>]*>([^<]+)</resumptionToken>", text)
                    url = f"{OAI}&resumptionToken={urllib.parse.quote(token[1])}" if token else ""
                else:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_text(json.dumps(day_found))
                found[field] |= day_found
            print(f"{YEAR}-{month:02}: " + ", ".join(f"{f} {len(p)}" for f, p in found.items()), flush=True)
    rows, taken = {}, set()
    for field, count in SETS.items():
        # A paper can be in several sets; it counts for the first. Within a set, the main fields take turns.
        by_kind = defaultdict(list)
        for one in found[field].values():
            if one["name"] not in taken:
                by_kind[one["field"]].append(one)
        lists = [pick(some, len(some)) for _, some in sorted(by_kind.items())]
        some = [one for turn in range(max(map(len, lists), default=0)) for one in (lst[turn] for lst in lists if turn < len(lst))]
        for one in some[:count]:
            rows[one["name"]] = one
            taken.add(one["name"])
    # The papers whose PDFs we read already, with their licences checked in the same way.
    with open(SOURCES / "pdfs_2026.tsv") as f:
        for one in csv.DictReader(f, delimiter="\t"):
            if one["source"] == "arxiv" and one["name"] not in rows:
                number = one["name"].split("-")[1]
                rows[one["name"]] = one | {"url": f"https://arxiv.org/e-print/{number}", "field": ""}
    return list(rows.values())


def pmc(count: int = 1500) -> list[dict]:
    """Papers of journals whose XML keeps formulas as LaTeX, as those of Springer Nature mostly do."""
    papers = {}
    for month in range(1, 13):
        for days in ("01 TO {0}-{1:02}-10", "11 TO {0}-{1:02}-20", "21 TO {0}-{1:02}-28"):
            query = '(LICENSE:"CC BY" OR LICENSE:"CC0") AND IN_EPMC:y AND LANG:eng AND (PUBLISHER:"Springer" OR PUBLISHER:"BMC" OR PUBLISHER:"Nature")'
            query += f" AND FIRST_PDATE:[{YEAR}-{month:02}-" + days.format(YEAR, month) + "]"
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=lite&pageSize=1000&query="
            try:
                answer = json.loads(get(url + urllib.parse.quote(query) + "&cursorMark=*"))
            except (OSError, ValueError):
                continue
            for p in answer["resultList"]["result"]:
                if "pmcid" in p:
                    papers[p["pmcid"]] = p
    store = "https://pmc-oa-opendata.s3.amazonaws.com/"

    def look(number):
        try:
            about = json.loads(get(f"{store}{number}.1/{number}.1.json", tries=1))
        except (OSError, ValueError):
            return None
        if about["license_code"] not in ("CC BY", "CC0") or about["is_historical_ocr"]:
            return None
        one = row(f"pmc-{number}", "pmc", about["license_code"], f"https://doi.org/{about['doi']}", f"{store}{number}.1/{number}.1.xml")
        one["field"] = papers[number].get("journalTitle", "")[:60]
        return one

    numbers = sorted(papers, key=order)[: count * 3 // 2]
    with ThreadPoolExecutor(8) as pool:
        return pick([r for r in pool.map(look, numbers) if r], count)


def download(one: dict) -> str:
    if one["source"] == "pmc":
        path, start = XML / f"{one['name']}.xml", (b"<",)
    else:
        path, start = TEX / f"{one['name']}.src", (b"\x1f\x8b",)  # gzip: a tar file or one .tex
    if path.exists() or path.with_suffix(".none").exists():
        return "there"
    # Programs are to use arXiv's export address, which gives the same files.
    url = one["url"].replace("https://arxiv.org/e-print/", "https://export.arxiv.org/src/")
    try:
        data = get(url, tries=2)
    except (OSError, http.client.HTTPException) as e:  # a cut answer is IncompleteRead
        return f"failed {getattr(e, 'code', '')}"
    finally:
        if one["source"] == "arxiv":
            time.sleep(3)
    if not data.lstrip().startswith(start) or len(data) > MOST_BYTES or (one["source"] == "pmc" and b"<tex-math" not in data):
        path.with_suffix(".none").touch()  # so that it isn't asked for again
        return "not used"
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.rename(path)
    return "new"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update", nargs="*", choices=("arxiv", "pmc"), help="the sources to look through, or all")
    p.add_argument("--only", choices=("arxiv", "pmc"), help="download from one source only")
    a = p.parse_args()
    TEX.mkdir(parents=True, exist_ok=True)
    XML.mkdir(parents=True, exist_ok=True)
    if a.update is not None:
        names = a.update or ["arxiv", "pmc"]
        rows = []
        if LIST.exists():
            with open(LIST) as f:
                rows = [r for r in csv.DictReader(f, delimiter="\t") if r["source"] not in names]
        for name in names:
            some = {"arxiv": arxiv, "pmc": pmc}[name]()
            print(name, len(some), flush=True)
            rows += some
        with open(LIST, "w", newline="") as f:
            out = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
            out.writeheader()
            out.writerows(sorted(rows, key=lambda r: r["name"]))
        return
    with open(LIST) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if not a.only or r["source"] == a.only]
    counts = Counter()
    slow = sorted((r for r in rows if r["source"] == "arxiv"), key=lambda r: order(r["name"]))
    fast = [r for r in rows if r["source"] != "arxiv"]
    with ThreadPoolExecutor(6) as pool:
        later = pool.map(download, fast)
        for i, one in enumerate(slow):
            counts[one["source"], download(one)] += 1
            if i % 100 == 99:
                print(f"arxiv: {i + 1} of {len(slow)}", dict(counts), flush=True)
        for one, result in zip(fast, later):
            counts[one["source"], result] += 1
    for (source, result), n in sorted(counts.items()):
        print(f"{source}: {n} {result}")


if __name__ == "__main__":
    main()
