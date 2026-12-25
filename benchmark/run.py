# SPDX-License-Identifier: Apache-2.0
"""Runs OCR engines on the same page images, and keeps their raw output.

usage: run.py accuracy [--engines A,B] [--sets omnidoc,omnidoc-margin,bhl,olmocr] [--limit N]
       run.py speed    [--engines A,B] [--cores 1,2,4] [--repeats N] [--limit N]

Every engine runs its best setup: one single-threaded worker process per core, each kept on its own
core, which takes the next page when it is done with one. Engines are loaded and have read one page
before the clock starts. Run setup.sh and data.py first, and score.py and report.py afterwards.

Results go to $NETRA_BENCH_HOME/results: RUN/ENGINE.jsonl has one line per page with its text and
time, and RUN/ENGINE.json what was run. A run that is already there isn't repeated, unless --again.
"""

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("NETRA_BENCH_HOME", Path.home() / "netra-bench"))

# The environment that each engine runs in. Their versions are in setup.sh and report.py.
ENVIRONMENTS = {
    "tesseract": "score",
    "tesseract-best": "score",
    "ppocr-tiny": "rapid",
    "ppocr-small": "rapid",
    "indra": "indra",
    "indra-no-math": "indra",
    "indra-tiny": "indra",
    "ocria-nano-1": "ocria1",
    "ocria-nano-1.5": "ocria15",
    "netra": "score",
    "netra-avx2": "score",
    "netra-unproved": "score",
    "netra-markdown": "score",
}
DEFAULT = "netra,netra-avx2,indra-tiny,indra,ocria-nano-1,ocria-nano-1.5,tesseract,ppocr-tiny,ppocr-small"
SECONDS_FOR_A_PAGE = 300


class Worker:
    def __init__(self, engine: str, core: int, log):
        environment = ENVIRONMENTS[engine.removesuffix("+blocks")]
        variables = os.environ | {
            "OMP_THREAD_LIMIT": "1",
            "OMP_NUM_THREADS": "1",
            "NETRA_BENCH_HOME": str(HOME),
            "LITEPARSE_MODEL_DIR": str(HOME / "models" / environment),
            "HF_HUB_OFFLINE": "1",
        }
        python = HOME / f"venv-{environment}/bin/python"
        self.process = subprocess.Popen(
            ["taskset", "-c", str(core), python, ROOT / "benchmark/worker.py", engine],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=variables,
            text=True,
        )

    def receive(self) -> dict:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the worker has stopped")
        return json.loads(line)

    def read(self, page: dict) -> dict:
        # An engine that hangs loses its page and stops the run, so that nobody waits for hours.
        alarm = threading.Timer(SECONDS_FOR_A_PAGE, self.process.kill)
        alarm.start()
        try:
            print(json.dumps(page), file=self.process.stdin, flush=True)
            return self.receive()
        finally:
            alarm.cancel()

    def finish(self) -> float:
        self.process.stdin.close()
        memory = self.receive()["peak_mb"]
        self.process.wait(30)
        return memory


def measure(engine: str, pages: list[dict], cores: int) -> tuple[list[dict], dict]:
    """Reads the pages with one worker on each of so many cores."""
    log = open(HOME / "results" / f"{engine}.log", "a")
    workers = [Worker(engine, core, log) for core in sorted(os.sched_getaffinity(0))[:cores]]
    for worker in workers:
        assert worker.receive()["ready"]
    together(workers, lambda worker: worker.read(pages[0]))

    waiting = queue.SimpleQueue()
    for page in pages:
        waiting.put(page)
    results, ends = [], []

    def work(worker: Worker):
        while True:
            try:
                page = waiting.get_nowait()
            except queue.Empty:
                break
            results.append(worker.read(page))
        ends.append(time.perf_counter())

    start = time.perf_counter()
    together(workers, work)
    seconds = max(ends) - start
    memory = [worker.finish() for worker in workers]
    order = {page["id"]: place for place, page in enumerate(pages)}
    results.sort(key=lambda result: order[result["id"]])
    return results, {
        "pages": len(pages),
        "failed": sum("error" in result for result in results),
        "cores": cores,
        "seconds": round(seconds, 3),
        "pages_per_second": round(len(pages) / seconds, 3),
        "peak_mb": max(memory),
    }


def together(workers: list[Worker], work):
    """Runs work(worker) for all workers at once, and passes on the first error."""
    errors = []

    def guarded(worker):
        try:
            work(worker)
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=guarded, args=(worker,)) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        for worker in workers:
            worker.process.kill()
        raise errors[0]


def machine() -> dict:
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {
        "cpu": next(line.split(":")[1].strip() for line in cpu if line.startswith("model name")),
        "machine_cores": os.cpu_count(),
        "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "system": platform.platform(),
        "commit": commit.stdout.strip(),
        "date": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
        "command": " ".join(["benchmark/run.py", *sys.argv[1:]]),
    }


def run(name: str, engine: str, pages: list[dict], cores: int, again: bool):
    folder = HOME / "results" / name
    if (folder / f"{engine}.json").exists() and not again:
        return
    folder.mkdir(parents=True, exist_ok=True)
    # On single blocks, Tesseract and Netra have a mode for them. The others have no such setting.
    has_mode = engine.startswith(("tesseract", "netra"))
    variant = engine + "+blocks" if name.startswith("omnidoc") and has_mode else engine
    try:
        results, summary = measure(variant, pages, cores)
    except Exception as error:
        print(f"{name:>14}  {engine:<20} FAILED: {error}", flush=True)
        return
    with open(folder / f"{engine}.jsonl", "w", encoding="utf-8") as file:
        for result in results:
            print(json.dumps(result, ensure_ascii=False), file=file)
    (folder / f"{engine}.json").write_text(json.dumps(summary | machine(), indent=1))
    print(
        f"{name:>14}  {engine:<20} {summary['pages_per_second']:8.2f} pages/s on {cores}, "
        f"{summary['peak_mb']:6.0f} MB, {summary['failed']} failed",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(usage=__doc__)
    parser.add_argument("mode", choices=("accuracy", "speed"))
    parser.add_argument("--engines", default=DEFAULT)
    parser.add_argument("--sets", default="omnidoc,omnidoc-margin,bhl,olmocr")
    parser.add_argument("--cores", default="1,2,4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--again", action="store_true")
    options = parser.parse_args()
    engines = options.engines.split(",")
    for engine in engines:
        if engine not in ENVIRONMENTS:
            parser.error(f"unknown engine {engine}, known: {', '.join(ENVIRONMENTS)}")

    def pages(name: str) -> list[dict]:
        lines = (HOME / "data" / name / "manifest.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines][: options.limit]

    if options.mode == "accuracy":
        for name in options.sets.split(","):
            for engine in engines:
                run(name, engine, pages(name), len(os.sched_getaffinity(0)), options.again)
        return
    # Engines take turns, so that a slow minute of a shared machine doesn't hit only one of them.
    for repeat in range(1, options.repeats + 1):
        for cores in map(int, options.cores.split(",")):
            for engine in engines:
                run(f"speed/{cores}-{repeat}", engine, pages("speed"), cores, options.again)


if __name__ == "__main__":
    main()
