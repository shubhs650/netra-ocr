# SPDX-License-Identifier: Apache-2.0
"""Downloads modern PDFs that carry their own exact text: DATA/pdfs/NAME.pdf. The papers from PubMed
Central have their text with its structure in DATA/xml/NAME.xml, too, for `train_structure.py`.

    python train/fetch_pdfs.py            the documents that train/data_sources/pdfs_2026.tsv lists
    python train/fetch_pdfs.py --update [SOURCE ...]
                                          looks for documents again, about 10 minutes for all
    python train/fetch_pdfs.py --more [--update]
                                          thousands of further papers for the larger readers, in pdfs_more.tsv.
                                          Only those of arXiv are kept on the disk: `make_pdf_lines.py --more` gets
                                          each of the others itself.

`make_pdf_lines.py` turns their pages into lines. Every document was first published in 2026, after
the public OCR benchmarks were made, so none of them can be a page that we are measured on. All of
them allow any use, some if their authors are named, which the list does by its links:

- arxiv: papers under CC BY 4.0 or CC0
- pmc: papers under CC BY or CC0, from the open data set of PubMed Central
- govinfo, register: documents of the government of the USA, in the public domain
- nasa: reports that NASA marks as the government's own work, for public use
- govuk: publications of the government of the UK, under the Open Government Licence 3.0
- zenodo: slides, posters and lessons under CC BY 4.0, which have more kinds of design than the rest
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_fonts import get  # noqa: E402
from netra.paths import DATA, SOURCES  # noqa: E402

LIST = SOURCES / "pdfs_2026.tsv"
MORE = SOURCES / "pdfs_more.tsv"
PDFS = DATA / "pdfs"
XML = DATA / "xml"
YEAR = 2026
MOST_BYTES = 25_000_000
SLOW = {"arxiv": 3, "zenodo": 1.5}  # seconds between two downloads, one at a time
FIELDS = ("name", "source", "split", "licence", "page", "url")


def order(text: str) -> bytes:
    """A fixed order that has nothing to do with the documents."""
    return hashlib.sha256(text.encode()).digest()


def pick(rows, count):
    return sorted(rows, key=lambda row: order(row["name"]))[:count]


def row(name, source, licence, page, url):
    return dict(name=re.sub(r"[^\w.\-]", "_", name), source=source, licence=licence, page=page, url=url,
                split="test" if order("split " + name)[0] < 26 else "train")


def arxiv(count, each=6):
    allowed = {"http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
               "http://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0"}
    found = {}
    for month in range(1, 12):
        for field in ("physics", "cs", "math", "stat", "q-bio", "econ", "eess", "q-fin"):
            day = 3 + (month * 5 + len(field)) % 24
            url = "https://oaipmh.arxiv.org/oai?verb=ListRecords&metadataPrefix=arXiv"
            url += f"&from={YEAR}-{month:02}-{day:02}&until={YEAR}-{month:02}-{day + 1:02}&set={field}"
            try:
                text = get(url).decode()
            except OSError:
                continue
            papers = []
            for record in text.split("<record>")[1:]:
                number = re.search(r"<id>(\d{4}\.\d{5})</id>", record)
                licence = re.search(r"<license>([^<]*)", record)
                if number and licence and licence[1] in allowed and number[1].startswith(str(YEAR)[2:]):
                    page = f"https://arxiv.org/abs/{number[1]}"
                    papers.append(row(f"arxiv-{number[1]}", "arxiv", allowed[licence[1]], page, f"https://arxiv.org/pdf/{number[1]}"))
            for paper in pick(papers, each):
                found[paper["name"]] = paper
            time.sleep(3)  # as arXiv asks
    return pick(found.values(), count)


def pmc(count, each=3):
    """At most `each` papers of a journal, so that many publishers' layouts are in it."""
    store = "https://pmc-oa-opendata.s3.amazonaws.com/"
    papers = {}
    for month in range(1, 13):
        for days in ("01 TO {0}-{1:02}-07", "15 TO {0}-{1:02}-20"):
            query = f'(LICENSE:"CC BY" OR LICENSE:"CC0") AND HAS_PDF:y AND IN_EPMC:y AND LANG:eng AND FIRST_PDATE:[{YEAR}-{month:02}-'
            query += days.format(YEAR, month) + "]"
            mark = "*"
            for _ in range(3):
                url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=lite&pageSize=1000&query="
                found = json.loads(get(url + urllib.parse.quote(query) + "&cursorMark=" + urllib.parse.quote(mark)))
                for p in found["resultList"]["result"]:
                    if "pmcid" in p:
                        papers[p["pmcid"]] = p.get("journalTitle", "")
                mark = found.get("nextCursorMark")
                if not mark:
                    break
    journals = defaultdict(list)
    for number, journal in sorted(papers.items(), key=lambda p: order(p[0])):
        if len(journals[journal]) < each:
            journals[journal].append(number)
    numbers = sorted((n for some in journals.values() for n in some), key=order)[: count * 5 // 4]

    def look(number):
        try:
            about = json.loads(get(f"{store}{number}.1/{number}.1.json", tries=1))
        except OSError:
            return None
        if about["license_code"] not in ("CC BY", "CC0") or not about.get("pdf_url") or about["is_historical_ocr"]:
            return None
        return row(f"pmc-{number}", "pmc", about["license_code"], f"https://doi.org/{about['doi']}", f"{store}{number}.1/{number}.1.pdf")

    with ThreadPoolExecutor(8) as pool:
        return pick([r for r in pool.map(look, numbers) if r], count)


def govinfo(count):
    rows = []
    shares = {"CRPT": 0.3, "CHRG": 0.25, "BILLS": 0.15, "PLAW": 0.05, "CDOC": 0.1, "CPRT": 0.1, "CFR": 0.05}
    for kind, share in shares.items():
        text = get(f"https://www.govinfo.gov/sitemap/{kind}_{YEAR}_sitemap.xml").decode()
        names = sorted(set(re.findall(r"app/details/([\w\-]+)", text)))
        some = [row(f"govinfo-{n}", "govinfo", "public domain (US government)", f"https://www.govinfo.gov/app/details/{n}",
                    f"https://www.govinfo.gov/content/pkg/{n}/pdf/{n}.pdf") for n in names]
        rows += pick(some, round(count * share))
    return rows


def register(count):
    rows = []
    for month in range(1, 13):
        url = f"https://www.federalregister.gov/api/v1/documents.json?per_page=200&fields[]=pdf_url&fields[]=html_url&fields[]=document_number&conditions[publication_date][is]={YEAR}-{month:02}-"
        for day in (6, 14, 22):
            found = json.loads(get(url.replace("[", "%5B").replace("]", "%5D") + f"{day:02}"))
            for d in found.get("results", []):
                if d.get("pdf_url"):
                    rows.append(row(f"register-{d['document_number']}", "register", "public domain (US government)", d["html_url"], d["pdf_url"]))
    return pick(rows, count)


def nasa(count):
    rows = []
    for start in range(0, 1200, 100):
        url = f"https://ntrs.nasa.gov/api/citations/search?published.gte={YEAR}-01-01&distributionDate.gte={YEAR}-01-01&page.size=100&page.from={start}"
        for r in json.loads(get(url))["results"]:
            rights = (r.get("copyright") or {})
            if rights.get("determinationType") != "GOV_PUBLIC_USE_PERMITTED" or rights.get("containsThirdPartyMaterial"):
                continue
            links = [d["links"].get("pdf") for d in r.get("downloads", []) if d.get("mimetype", "application/pdf") == "application/pdf"]
            if links and links[0]:
                rows.append(row(f"nasa-{r['id']}", "nasa", "public domain (US government)", f"https://ntrs.nasa.gov/citations/{r['id']}",
                                "https://ntrs.nasa.gov" + links[0]))
    return pick({r["name"]: r for r in rows}.values(), count)


def govuk(count):
    pages = set()
    for kind in ("guidance", "statutory_guidance", "research", "policy_paper", "corporate_report", "official_statistics",
                 "form", "independent_report", "impact_assessment", "transparency", "notice", "consultation_outcome", "map"):
        for start in (0, 300):
            url = f"https://www.gov.uk/api/search.json?filter_content_store_document_type={kind}&count=100&start={start}&fields=link&order=-public_timestamp"
            pages |= {r["link"] for r in json.loads(get(url))["results"] if r["link"].startswith("/government/")}

    def look(link):
        try:
            about = json.loads(get("https://www.gov.uk/api/content" + link, tries=1))
        except (OSError, ValueError):
            return None
        files = [f for f in about.get("details", {}).get("attachments", []) if f.get("content_type") == "application/pdf"]
        if about.get("locale") != "en" or not (about.get("first_published_at") or "").startswith(str(YEAR)) or not files:
            return None
        return row("govuk-" + link.rsplit("/", 1)[1][:60], "govuk", "OGL 3.0", "https://www.gov.uk" + link, files[0]["url"])

    with ThreadPoolExecutor(4) as pool:
        return pick([r for r in pool.map(look, sorted(pages, key=order)[: count * 6]) if r], count)


def zenodo(count, each=2):
    """At most `each` works of an author, a third of each kind."""
    rows = []
    for kind in ("presentation", "poster", "lesson"):
        found = {}
        for month in range(1, 13):
            query = f"metadata.publication_date:[{YEAR}-{month:02}-01 TO {YEAR}-{month:02}-31] AND metadata.languages.id:eng"
            query += " AND metadata.rights.id:cc-by-4.0 AND files.types:pdf"
            url = f"https://zenodo.org/api/records?type={kind}&size=25&q=" + urllib.parse.quote(query)
            for r in [r for page in (1, 3) for r in json.loads(get(f"{url}&page={page}"))["hits"]["hits"]]:
                files = [f for f in r["files"] if f["key"].lower().endswith(".pdf")]
                is_free = r["metadata"].get("license", {}).get("id") == "cc-by-4.0"
                if len(files) == 1 and files[0]["size"] < 15_000_000 and is_free and r["created"].startswith(str(YEAR)):
                    one = row(f"zenodo-{r['id']}", "zenodo", "CC BY 4.0", f"https://doi.org/{r['doi']}", files[0]["links"]["self"])
                    found[one["name"]] = (r["metadata"]["creators"][0]["name"], one)
            time.sleep(5)  # 30 searches a minute are allowed
        authors, some = Counter(), []
        for name in sorted(found, key=order):
            author, one = found[name]
            authors[author] += 1
            if authors[author] <= each:
                some.append(one)
        rows += some[: count // 3]
    return rows


def more(known: set[str]) -> list[dict]:
    """Papers for training that aren't in the first list."""
    found = pmc(7000, 25) + arxiv(1800, 34)
    return [r | {"split": "train"} for r in found if r["name"] not in known]


SOURCES_OF = {"govuk": (govuk, 170), "nasa": (nasa, 110), "register": (register, 80), "govinfo": (govinfo, 140),
              "pmc": (pmc, 520), "arxiv": (arxiv, 280), "zenodo": (zenodo, 450)}


def download(one) -> str:
    if one["source"] == "pmc":
        number = one["name"].split("-")[1]
        fetch(one, one["url"].removesuffix(".pdf") + ".xml", XML / f"{number}.xml", b"<")
    return fetch(one, one["url"], PDFS / f"{one['name']}.pdf", b"%PDF")


def fetch(one, url, path, start) -> str:
    if path.exists():
        return "there"
    try:
        data = get(url, tries=2)
    except OSError as e:
        return f"failed {getattr(e, 'code', '')}"
    if one["source"] in SLOW:
        time.sleep(SLOW[one["source"]])
    if not data.lstrip().startswith(start) or len(data) > MOST_BYTES:
        return "not used"
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.rename(path)
    return "new"


def write_list(path: Path, rows):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(rows, key=lambda r: r["name"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update", nargs="*", choices=list(SOURCES_OF), help="the sources to look through, or all")
    p.add_argument("--more", action="store_true", help="the list of further papers")
    a = p.parse_args()
    PDFS.mkdir(parents=True, exist_ok=True)
    XML.mkdir(exist_ok=True)
    if a.more:
        if a.update is not None:
            with open(LIST) as f:
                known = {r["name"] for r in csv.DictReader(f, delimiter="\t")}
            write_list(MORE, more(known))
        with open(MORE) as f:
            rows = [r for r in csv.DictReader(f, delimiter="\t") if r["source"] == "arxiv"]
        for i, one in enumerate(rows, 1):
            result = download(one)
            if i % 50 == 0 or result.startswith("failed"):
                print(f"{i} of {len(rows)}: {one['name']} {result}", flush=True)
        return
    if a.update is not None:
        names = a.update or list(SOURCES_OF)
        rows = []
        if LIST.exists():
            with open(LIST) as f:
                rows = [r for r in csv.DictReader(f, delimiter="\t") if r["source"] not in names]
        for name in names:
            find, count = SOURCES_OF[name]
            some = find(count)
            print(name, len(some), flush=True)
            rows += some
        write_list(LIST, rows)
    with open(LIST) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # One at a time from arXiv and from Zenodo, and a few at a time from the others.
    others = sorted((r for r in rows if r["source"] not in SLOW), key=lambda r: order(r["name"]))
    counts = Counter()
    with ThreadPoolExecutor(5) as pool, ThreadPoolExecutor(len(SLOW)) as slow_pool:
        slow = {name: [r for r in rows if r["source"] == name] for name in SLOW}
        jobs = {name: slow_pool.submit(lambda some: [download(r) for r in some], some) for name, some in slow.items()}
        for one, result in zip(others, pool.map(download, others)):
            counts[one["source"], result] += 1
        for name, job in jobs.items():
            counts.update((name, result) for result in job.result())
    for (source, result), n in sorted(counts.items()):
        print(f"{source}: {n} {result}")


if __name__ == "__main__":
    main()
