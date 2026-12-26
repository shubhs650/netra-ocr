# SPDX-License-Identifier: Apache-2.0
"""Runs the jobs of a plan on a rented GPU, one after the other or side by side, until none is left.

    python train/gpu/supervise.py train/gpu/plan.toml --work /workspace/netra-data/work [--hours 60] [--at-end COMMAND]

A plan is a file with one [[job]] for each:

    name      also of its log, WORK/logs/NAME.log
    command   for bash, started in the repository. Any of its commands that fails ends it, as with `set -e`
    after     names of jobs that have to be done before
    ended     names of jobs that have to be over before, done or not
    memory    of the GPU, in GB. Jobs run side by side as long as the memory, the cores and the slots last.
    cores     that it keeps busy
    hours     that it is expected to take, for the forecast
    filler    true for work that is only worth it while the GPU would have nothing to do. It is stopped when
              other work can start, and goes on afterwards, so its command has to go on from where it was.

The plan is read again when it changes, so jobs can be added while others run. A job that fails starts again,
three times at most, and holds up only those that need it. So does a job that writes nothing for --quiet hours, as
it hangs. A job held up so counts as over for those that only wait for it to end. A job that is done isn't run again,
also not
after a restart of the machine. WORK/state.json always tells how things stand. Files in WORK/orders do the
rest: `stop` ends everything, `skip-NAME` drops a job, `again-NAME` runs one again.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIES = 3
SHELL = ["bash", "-e", "-o", "pipefail", "-c"]
KNOWN = {"name", "command", "after", "ended", "memory", "cores", "hours", "filler"}


def read_plan(path: Path) -> dict[str, dict]:
    """The jobs by name. Raises ValueError if the plan can't be right."""
    jobs = {}
    for job in tomllib.loads(path.read_text()).get("job", []):
        unknown = job.keys() - KNOWN
        if unknown or not job.get("name") or not job.get("command"):
            raise ValueError(f"job {job.get('name')}: {'unknown ' + str(unknown) if unknown else 'no name or command'}")
        if job["name"] in jobs:
            raise ValueError(f"two jobs are called {job['name']}")
        jobs[job["name"]] = {"after": [], "ended": [], "memory": 0, "cores": 1, "hours": 0, "filler": False} | job
    done: set[str] = set()
    left = dict(jobs)
    while left:
        ready = [n for n, j in left.items() if {*j["after"], *j["ended"]} <= done]
        if not ready:
            raise ValueError(f"these jobs wait for each other, or for one that isn't there: {', '.join(left)}")
        done |= set(ready)
        for n in ready:
            del left[n]
    return jobs


def gpu() -> dict:
    """How busy the GPU is, or nothing where there is none."""
    if not shutil.which("nvidia-smi"):
        return {}
    ask = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    found = subprocess.run(["nvidia-smi", f"--query-gpu={ask}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    try:
        busy, used, total, heat, power = (float(x) for x in found.stdout.splitlines()[0].split(","))
    except (IndexError, ValueError):
        return {}
    return {"busy_percent": busy, "memory_gb": round(used / 1024, 1), "of_gb": round(total / 1024, 1), "celsius": heat, "watts": power}


class Supervisor:
    def __init__(self, a):
        self.a = a
        self.logs, self.orders = a.work / "logs", a.work / "orders"
        for folder in (self.logs, self.orders):
            folder.mkdir(parents=True, exist_ok=True)
        self.path = a.work / "state.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"jobs": {}, "seconds": 0.0, "busy": []}
        for job in self.state["jobs"].values():
            if job["state"] == "running":
                job["state"] = "waiting"  # the machine went down
        self.running: dict[str, subprocess.Popen] = {}
        self.plan, self.changed, self.trouble = {}, 0.0, ""
        self.idle_since = time.time()

    def say(self, text: str):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(self.a.work / "events.log", "a") as f:
            print(line, file=f)

    def of(self, name: str) -> dict:
        return self.state["jobs"].setdefault(name, {"state": "waiting", "tries": 0, "hours": 0.0})

    def look_at_plan(self):
        changed = self.a.plan.stat().st_mtime
        if changed == self.changed:
            return
        self.changed = changed
        try:
            self.plan, self.trouble = read_plan(self.a.plan), ""
            self.say(f"plan with {len(self.plan)} jobs")
        except (ValueError, tomllib.TOMLDecodeError) as error:
            self.trouble = f"the new plan can't be used: {error}"
            self.say(self.trouble)

    def start(self, name: str):
        job, own = self.plan[name], self.of(name)
        log = open(self.logs / f"{name}.log", "a")
        print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {job['command']}", file=log, flush=True)
        # A session of its own, so that stopping it reaches all that it started.
        self.running[name] = subprocess.Popen([*SHELL, job["command"]], cwd=ROOT, stdout=log, stderr=log,
                                              env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                              stdin=subprocess.DEVNULL, start_new_session=True)
        own |= {"state": "running", "since": time.time()}
        self.say(f"started {name}")

    def end(self, name: str, state: str):
        own = self.of(name)
        own["hours"] = round(own["hours"] + (time.time() - own.pop("since", time.time())) / 3600, 3)
        own["state"] = state
        self.running.pop(name, None)

    def stop(self, name: str, state: str):
        """Asks a job to end, and makes it end after 30 seconds."""
        p = self.running[name]
        for how in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, how)
                p.wait(30)
                break
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:
                break
        self.end(name, state)
        self.say(f"stopped {name}")

    def collect(self):
        for name, p in list(self.running.items()):
            if p.poll() is None:
                continue
            own = self.of(name)
            if p.returncode == 0:
                self.end(name, "done")
                self.say(f"done {name} after {own['hours']:.2f} hours")
                continue
            own["tries"] += 1
            self.end(name, "failed" if own["tries"] >= TRIES else "waiting")
            own["not_before"] = time.time() + self.a.wait * own["tries"]
            self.say(f"{name} ended with {p.returncode}, {own['tries']} of {TRIES} tries: {own['state']}")

    def watch(self):
        """A job whose log hasn't grown for so long hangs, for example in a pool whose workers have died. Stopping it
        counts as a try, so that what waits for it goes on."""
        now = time.time()
        for name in list(self.running):
            own = self.of(name)
            log = self.logs / f"{name}.log"
            quiet = now - max(log.stat().st_mtime if log.exists() else 0, own.get("since", now))
            if quiet <= self.a.quiet * 3600:
                continue
            self.stop(name, "waiting")
            own["tries"] += 1
            own["state"] = "failed" if own["tries"] >= TRIES else "waiting"
            own["not_before"] = now + self.a.wait * own["tries"]
            self.say(f"{name} wrote nothing for {quiet / 3600:.1f} hours, {own['tries']} of {TRIES} tries: {own['state']}")

    def follow_orders(self) -> bool:
        """False if everything has to stop."""
        for order in self.orders.iterdir():
            kind, _, name = order.name.partition("-")
            order.unlink()
            self.say(f"order: {kind} {name}")
            if kind == "stop":
                return False
            if kind == "skip":
                if name in self.running:
                    self.stop(name, "skipped")
                self.of(name)["state"] = "skipped"
            if kind == "again" and name not in self.running:
                self.of(name).update(state="waiting", tries=0)
        return True

    def hold(self):
        """A job that needs one that failed can't run, so it is held, which counts as over for `ended`. It waits
        again when the one that failed is run again."""
        changed = True
        while changed:
            changed = False
            for name, job in self.plan.items():
                own = self.of(name)
                needs = [m for m in job["after"] if self.of(m)["state"] in ("failed", "held")]
                if own["state"] == "waiting" and needs:
                    own["state"], changed = "held", True
                    self.say(f"{name} is held, as {', '.join(needs)} failed or is held")
                elif own["state"] == "held" and not needs:
                    own["state"], changed = "waiting", True

    def ready(self) -> list[str]:
        """Jobs that could start now, in the order of the plan, and fillers last."""
        self.hold()
        now = time.time()
        found = [n for n, j in self.plan.items()
                 if self.of(n)["state"] == "waiting" and self.of(n).get("not_before", 0) <= now
                 and all(self.of(m)["state"] in ("done", "skipped") for m in j["after"])
                 and all(self.of(m)["state"] in ("done", "skipped", "failed", "held") for m in j["ended"])]
        return sorted(found, key=lambda n: self.plan[n]["filler"])

    def fits(self, name: str, beside: list[str]) -> bool:
        jobs = [self.plan[n] for n in (name, *beside) if n in self.plan]
        on_gpu = [j for j in jobs if j["memory"]]
        return (sum(j["memory"] for j in jobs) <= self.a.memory and sum(j["cores"] for j in jobs) <= self.a.cores
                and len(on_gpu) <= self.a.slots) or not beside

    def fill(self):
        for name in self.ready():
            if self.plan[name]["filler"]:
                if self.fits(name, list(self.running)):
                    self.start(name)
                continue
            real = [n for n in self.running if not self.plan.get(n, {}).get("filler")]
            if not self.fits(name, real):
                continue
            for filler in [n for n in self.running if n not in real]:
                if not self.fits(name, list(self.running)):
                    self.stop(filler, "waiting")
            self.start(name)

    def report(self, seconds: float):
        self.state["seconds"] += seconds
        now = gpu()
        if now:
            self.state["busy"] = (self.state["busy"] + [now["busy_percent"]])[-2880:]
        busy = self.state["busy"]
        left = sum(max(0, j["hours"] - self.of(n)["hours"]) for n, j in self.plan.items()
                   if self.of(n)["state"] in ("waiting", "running") and j["memory"] and not j["filler"])
        self.state |= {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": now, "running": sorted(self.running), "trouble": self.trouble,
                       "hours_used": round(self.state["seconds"] / 3600, 2), "hours_left_about": round(left, 1),
                       "gpu_busy_percent": round(sum(busy) / len(busy), 1) if busy else None}
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps(self.state, indent=1))
        part.rename(self.path)

    def run(self):
        last = time.time()
        why = "all jobs are done"
        while True:
            self.look_at_plan()
            self.collect()
            self.watch()
            if not self.follow_orders():
                why = "a stop was ordered"
                break
            self.fill()
            now = time.time()
            self.report(now - last)
            last = now
            if self.a.hours and self.state["seconds"] > self.a.hours * 3600:
                why = f"the {self.a.hours} hours are used up"
                break
            if self.running:
                self.idle_since = now
            waiting = any(self.of(n).get("not_before", 0) > now and self.of(n)["state"] == "waiting" for n in self.plan)
            if not self.running and not waiting and now - self.idle_since > self.a.patience * 60:
                break
            time.sleep(self.a.every)
        for name in list(self.running):
            self.stop(name, "waiting")
        self.say(f"ends: {why}")
        self.report(0)
        if self.a.at_end:
            subprocess.run([*SHELL, self.a.at_end], cwd=ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--memory", type=float, default=22, help="GB of the GPU to hand out")
    p.add_argument("--cores", type=int, default=os.cpu_count())
    p.add_argument("--slots", type=int, default=2, help="jobs on the GPU at once")
    p.add_argument("--hours", type=float, default=0, help="after which everything stops, over all restarts; 0 for no end")
    p.add_argument("--patience", type=float, default=30, help="minutes to wait for new jobs once none is left")
    p.add_argument("--wait", type=float, default=30, help="seconds before a failed job starts again, times its tries")
    p.add_argument("--quiet", type=float, default=3, help="hours without a word in its log after which a job counts as hung")
    p.add_argument("--every", type=float, default=15, help="seconds between two looks")
    p.add_argument("--at-end", default="", help="a command that saves money, such as one that stops the machine")
    Supervisor(p.parse_args()).run()


if __name__ == "__main__":
    main()
