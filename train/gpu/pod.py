# SPDX-License-Identifier: Apache-2.0
"""Drives a rented machine through its Jupyter server, as only plain HTTPS gets out of our own sessions.

Jupyter's own way to run commands needs WebSockets, which our proxy doesn't support. So commands go there as files,
and listen.py, which has to run on the machine, carries them out.

    export NETRA_POD_URL=https://ID-8888.proxy.runpod.net NETRA_POD_TOKEN=PASSWORD
    python train/gpu/pod.py run 'nvidia-smi'            a command; its output comes back as it is written.
                                                        It goes on there if this program is stopped.
    python train/gpu/pod.py put FILE.. FOLDER           files or folders. What is there in the same size stays.
    python train/gpu/pod.py get FILE.. FOLDER
    python train/gpu/pod.py setup                       this commit, Python and PyTorch, in /workspace/netra
    python train/gpu/pod.py start [supervise.py's options]
    python train/gpu/pod.py status                      jobs, runs, and how busy the GPU is
    python train/gpu/pod.py order stop|skip-NAME|again-NAME

The address and the password can also be the two lines of ~/.netra-pod. They never go into the repository.
"""

import argparse
import base64
import codecs
import json
import shlex
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = os.environ.get("NETRA_POD_HOME", "/workspace/netra")  # on the machine
PIECE = 24_000_000  # bytes in one request; the proxy takes up to 100 MB and 100 seconds
KEPT = Path.home() / ".netra-pod"
LISTEN = "curl -fsSL https://raw.githubusercontent.com/shubhs650/netra-ocr/main/train/gpu/listen.py | python3 -"


class Pod:
    def __init__(self):
        url, token = os.environ.get("NETRA_POD_URL"), os.environ.get("NETRA_POD_TOKEN")
        if not url and KEPT.exists():
            url, token = KEPT.read_text().split()[:2]
        if not url or not token:
            raise SystemExit("set NETRA_POD_URL and NETRA_POD_TOKEN first")
        at = urllib.parse.urlsplit(url)
        self.url, self.token = f"{at.scheme}://{at.netloc}", token
        self.root = None

    def ask(self, path: str, data=None, method=None, tries: int = 4, raw: bool = False, headers={}):
        body = None if data is None else json.dumps(data).encode()
        for i in range(tries):
            request = urllib.request.Request(self.url + path, body, method=method, headers={
                "Authorization": f"token {self.token}", "Content-Type": "application/json", "User-Agent": "curl/8", **headers})
            try:
                with urllib.request.urlopen(request, timeout=120) as r:
                    found = r.read()
                return found if raw else json.loads(found or b"null")
            except urllib.error.HTTPError as error:
                if error.code in (401, 403):
                    raise SystemExit("the machine doesn't accept the password in NETRA_POD_TOKEN")
                if error.code < 500 and error.code != 429:
                    raise
                problem = error
            except OSError as error:
                problem = error
            time.sleep(2**i)
        raise problem

    # Files. The server names them from its own root, which is / or the folder that it was started in.

    def base(self) -> str:
        if self.root is None:
            above = [str(p).rstrip("/") for p in reversed(Path(HOME).parents)]
            for root in above:
                try:
                    self.ask(f"/api/contents/{urllib.parse.quote(HOME[len(root) + 1 :])}/inbox?content=0")
                    self.root = root
                    return root
                except urllib.error.HTTPError as error:
                    if error.code != 404:
                        raise
            raise SystemExit(f"{HOME}/inbox isn't there. Paste this into a terminal of the machine:\n{LISTEN}")
        return self.root

    def named(self, path: str) -> str:
        if not path.startswith(self.base() + "/"):
            raise SystemExit(f"{path} isn't below {self.base() or '/'}, where the server can write")
        return urllib.parse.quote(path[len(self.base()) + 1 :])

    def size(self, path: str) -> int | None:
        try:
            return self.ask(f"/api/contents/{self.named(path)}?content=0")["size"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    def put(self, here: Path, there: str):
        """One file. It gets its name once it is whole."""
        size = here.stat().st_size
        part = there + ".part"
        name = self.named(part)
        with open(here, "rb") as f:
            pieces = max(1, -(-size // PIECE))
            for i in range(1, pieces + 1):
                text = base64.b64encode(f.read(PIECE)).decode()
                data = {"type": "file", "format": "base64", "content": text, "name": Path(part).name, "path": part}
                if pieces > 1:
                    data["chunk"] = i if i < pieces else -1
                # A piece that was sent twice would be in the file twice, so a failure starts the file again.
                self.ask(f"/api/contents/{name}", data, "PUT", tries=1 if pieces > 1 else 4)
        if self.size(part) != size:
            raise OSError(f"{there} didn't arrive whole")
        self.shell(f"mv -f {shlex.quote(part)} {shlex.quote(there)}")

    def get(self, there: str, here: Path):
        size = self.size(there)
        if size is None:
            raise SystemExit(f"{there} isn't there")
        here.parent.mkdir(parents=True, exist_ok=True)
        part = here.with_name(here.name + ".part")
        pieces = f"{HOME}/inbox/{uuid.uuid4().hex}"
        self.shell(f"mkdir {pieces} && split -a 4 -d -b {PIECE} {shlex.quote(there)} {pieces}/")
        with open(part, "wb") as f:
            for i in range(-(-size // PIECE)):
                f.write(self.ask(f"/files/{self.named(f'{pieces}/{i:04}')}", raw=True))
        self.shell(f"rm -r {pieces}")
        if part.stat().st_size != size:
            raise OSError(f"{there} didn't arrive whole")
        part.rename(here)

    # Commands.

    def run(self, command: str, quiet: bool = False) -> tuple[int, str]:
        """Runs a shell command there. Gives its exit code and what it printed."""
        name = f"{HOME}/inbox/{uuid.uuid4().hex}"
        at = self.named(name)
        self.ask(f"/api/contents/{at}.part", {"type": "file", "format": "text", "content": command + "\n"}, "PUT")
        self.ask(f"/api/contents/{at}.part", {"path": urllib.parse.unquote(at) + ".sh"}, "PATCH", tries=1)
        decoder, text, seen, begun, code = codecs.getincrementaldecoder("utf-8")("replace"), "", 0, time.time(), None
        while code is None:
            time.sleep(min(3, 0.3 + (time.time() - begun) / 20))
            if self.size(f"{name}.code") is not None:
                code = int(self.ask(f"/files/{at}.code", raw=True))
            size = self.size(f"{name}.log")
            if size is None and time.time() - begun > 30:
                raise SystemExit(f"nobody takes commands there. Paste this into a terminal of the machine:\n{LISTEN}")
            if size and size > seen:
                log = self.ask(f"/files/{at}.log", raw=True)
                new, seen = decoder.decode(log[seen:]), len(log)
                text += new
                if not quiet:
                    print(new, end="", flush=True)
        return code, text

    def shell(self, command: str) -> str:
        code, text = self.run(command, quiet=True)
        if code:
            raise RuntimeError(text[-2000:])
        return text


def put(pod: Pod, files: list[str], folder: str):
    jobs = []
    for name in map(Path, files):
        inside = [f for f in sorted(name.rglob("*")) if f.is_file()] if name.is_dir() else [name]
        jobs += [(f, f"{folder}/{f.relative_to(name.parent)}") for f in inside]
    folders = sorted({there.rsplit("/", 1)[0] for _, there in jobs})
    pod.shell(f"mkdir -p {shlex.join(folders)}")
    # A file that isn't there has the size -1.
    each = "\n".join(f"stat -c %s {shlex.quote(there)} 2>/dev/null || echo -1" for _, there in jobs)
    sizes = list(map(int, pod.shell(each).split()))
    todo = [job for job, size in zip(jobs, sizes) if job[0].stat().st_size != size]
    whole, start = sum(f.stat().st_size for f, _ in todo), time.time()
    print(f"{len(todo)} of {len(jobs)} files to send, {whole / 1e9:.2f} GB", flush=True)

    def send(job):
        for i in range(4):
            try:
                return pod.put(job[0], job[1])
            except (OSError, RuntimeError) as error:
                problem = error
                time.sleep(3**i)
        raise problem

    sent = 0
    with ThreadPoolExecutor(4) as pool:
        for (f, _), _ in zip(todo, pool.map(send, todo)):
            sent += f.stat().st_size
            print(f"{f}: {sent / 1e9:.2f} GB in {time.time() - start:.0f} s", flush=True)


def setup(pod: Pod):
    """Sends the last commit as an archive, so the machine needs no access to GitHub."""
    with tempfile.TemporaryDirectory() as folder:
        name = Path(folder) / "netra.tar.gz"
        subprocess.run(["git", "archive", "-o", name, "HEAD"], cwd=ROOT, check=True)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        put(pod, [str(name)], HOME)
    code, _ = pod.run(f"mkdir -p {HOME}/repo && cd {HOME}/repo && tar -xzf ../netra.tar.gz && echo {commit} > COMMIT && bash train/gpu/setup.sh {HOME}")
    if code:
        raise SystemExit(f"setup.sh ended with {code}")


def start(pod: Pod, options: list[str]):
    code, _ = pod.run(f"cd {HOME}/repo && bash train/gpu/start.sh {HOME} {shlex.join(options)}")
    if code:
        raise SystemExit(code)


def status(pod: Pod):
    code = f"""
import json, glob, os
def load(path):
    try: return json.load(open(path))
    except (OSError, ValueError): return None
print(json.dumps([load('{HOME}/data/work/state.json'), [load(f) for f in sorted(glob.glob('{HOME}/data/runs/*/status.json'), key=os.path.getmtime)]]))"""
    state, runs = json.loads(pod.shell(f"python3 -c {shlex.quote(code)}"))
    if not state:
        print("nothing was started yet")
        return
    gpu = state["gpu"]
    print(f"at {state['at']}, after {state['hours_used']} hours; about {state['hours_left_about']} hours of planned work left {state['trouble']}")
    if gpu:
        print(f"GPU {gpu['busy_percent']:.0f}% busy now and {state['gpu_busy_percent']}% on average, {gpu['memory_gb']} of {gpu['of_gb']} GB, {gpu['celsius']:.0f} °C")
    for name, job in state["jobs"].items():
        tries = f", {job['tries']} failed tries" if job["tries"] else ""
        print(f"  {job['state']:<8} {name:<24} {job['hours']:.2f} h{tries}")
    for run in filter(None, runs):
        rest = ", ".join(f"{k} {v}" for k, v in run.items() if k not in ("run", "state", "of", "at"))
        print(f"  run {run['run']}: {run['state']}, {rest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("run", "put", "get", "setup", "start", "status", "order"))
    p.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args()
    pod = Pod()
    if a.what == "run":
        sys.exit(pod.run(" ".join(a.rest))[0])
    elif a.what == "put":
        put(pod, a.rest[:-1], a.rest[-1].rstrip("/"))
    elif a.what == "get":
        for name in a.rest[:-1]:
            pod.get(name, Path(a.rest[-1]) / Path(name).name)
    elif a.what == "setup":
        setup(pod)
    elif a.what == "start":
        start(pod, a.rest)
    elif a.what == "status":
        status(pod)
    else:
        pod.shell(f"touch {HOME}/data/work/orders/{shlex.quote(a.rest[0])}")


if __name__ == "__main__":
    main()
