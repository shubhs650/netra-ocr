# SPDX-License-Identifier: Apache-2.0
"""Drives a rented machine through its Jupyter server, as only HTTPS gets out of our own sessions.

    export NETRA_POD_URL=https://ID-8888.proxy.runpod.net NETRA_POD_TOKEN=PASSWORD
    python train/gpu/pod.py run 'nvidia-smi'            a command; its output comes back as it is written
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
import json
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


class Pod:
    def __init__(self):
        url, token = os.environ.get("NETRA_POD_URL"), os.environ.get("NETRA_POD_TOKEN")
        if not url and KEPT.exists():
            url, token = KEPT.read_text().split()[:2]
        if not url or not token:
            raise SystemExit("set NETRA_POD_URL and NETRA_POD_TOKEN first")
        at = urllib.parse.urlsplit(url)
        self.url, self.token = f"{at.scheme}://{at.netloc}", token
        self.kernel = self.root = None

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
            # A kernel without a notebook starts there.
            self.root = self.python("import os; print(os.getcwd())").strip().rstrip("/")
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
        self.python(f"import os; os.replace({part!r}, {there!r})")

    def get(self, there: str, here: Path):
        size = self.size(there)
        if size is None:
            raise SystemExit(f"{there} isn't there")
        here.parent.mkdir(parents=True, exist_ok=True)
        part = here.with_name(here.name + ".part")
        piece = f"{there}.piece"
        with open(part, "wb") as f:
            while f.tell() < size:
                self.python(f"f = open({there!r}, 'rb'); f.seek({f.tell()}); open({piece!r}, 'wb').write(f.read({PIECE})); f.close()")
                f.write(self.ask(f"/files/{self.named(piece)}", raw=True))
        self.python(f"import os; os.path.exists({piece!r}) and os.remove({piece!r})")
        part.rename(here)

    # Commands.

    def python(self, code: str, show=None) -> str:
        """Runs Python there, and returns what it prints. `show` gets each piece of it at once."""
        from websockets.sync.client import connect

        if not self.kernel:
            self.kernel = self.ask("/api/kernels", {"name": "python3"}, "POST")["id"]
        session, number = uuid.uuid4().hex, uuid.uuid4().hex
        address = self.url.replace("http", "ws", 1) + f"/api/kernels/{self.kernel}/channels?session_id={session}"
        parts = []
        with connect(address, additional_headers={"Authorization": f"token {self.token}"}, max_size=None, open_timeout=60) as socket:
            head = {"msg_id": number, "session": session, "username": "", "msg_type": "execute_request", "version": "5.3"}
            content = {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}
            socket.send(json.dumps({"header": head, "parent_header": {}, "metadata": {}, "content": content, "channel": "shell", "buffers": []}))
            while True:
                message = json.loads(socket.recv())
                if message.get("parent_header", {}).get("msg_id") != number:
                    continue
                kind, content = message["header"]["msg_type"], message["content"]
                if kind == "stream":
                    parts.append(content["text"])
                    if show:
                        show(content["text"])
                elif kind == "error":
                    raise RuntimeError(f"{content['ename']}: {content['evalue']}")
                elif kind == "status" and content["execution_state"] == "idle":
                    return "".join(parts)

    def run(self, command: str, quiet: bool = False) -> tuple[int, str]:
        """Runs a shell command there. It ends with this program, so long work goes to `start`."""
        mark = uuid.uuid4().hex
        code = (f"import subprocess, sys\np = subprocess.Popen(['bash', '-c', {command!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                f"for line in p.stdout: print(line, end='', flush=True)\nprint({mark!r}, p.wait())")
        show = None if quiet else lambda text: print(text.split(mark)[0], end="", flush=True)
        text, _, code = self.python(code, show).rpartition(mark)
        return int(code), text

    def close(self):
        if self.kernel:
            self.ask(f"/api/kernels/{self.kernel}", method="DELETE")
            self.kernel = None


def put(pod: Pod, files: list[str], folder: str):
    jobs = []
    for name in map(Path, files):
        inside = [f for f in sorted(name.rglob("*")) if f.is_file()] if name.is_dir() else [name]
        jobs += [(f, f"{folder}/{f.relative_to(name.parent)}") for f in inside]
    folders = sorted({there.rsplit("/", 1)[0] for _, there in jobs})
    pod.python(f"import os\nfor f in {folders!r}: os.makedirs(f, exist_ok=True)")
    sizes = json.loads(pod.python(f"import json, os\nprint(json.dumps([os.path.getsize(f) if os.path.exists(f) else -1 for f in {[t for _, t in jobs]!r}]))"))
    todo = [job for job, size in zip(jobs, sizes) if job[0].stat().st_size != size]
    whole, start = sum(f.stat().st_size for f, _ in todo), time.time()
    print(f"{len(todo)} of {len(jobs)} files to send, {whole / 1e9:.2f} GB", flush=True)

    def send(job):
        for i in range(4):
            own = Pod()
            own.root = pod.base()
            try:
                return own.put(job[0], job[1])
            except (OSError, RuntimeError) as error:
                problem = error
                time.sleep(3**i)
            finally:
                own.close()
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
    code, _ = pod.run(f"cd {HOME}/repo && bash train/gpu/start.sh {HOME} {subprocess.list2cmdline(options)}")
    if code:
        raise SystemExit(code)


def status(pod: Pod):
    code = f"""
import json, glob, os
def load(path):
    try: return json.load(open(path))
    except (OSError, ValueError): return None
print(json.dumps([load('{HOME}/data/work/state.json'), [load(f) for f in sorted(glob.glob('{HOME}/data/runs/*/status.json'), key=os.path.getmtime)]]))"""
    state, runs = json.loads(pod.python(code))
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
    try:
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
            pod.python(f"open('{HOME}/data/work/orders/{a.rest[0]}', 'w').close()")
    finally:
        pod.close()


if __name__ == "__main__":
    main()
