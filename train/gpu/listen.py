# SPDX-License-Identifier: Apache-2.0
"""Runs on the rented machine, and carries out the commands that pod.py leaves there as files.

    curl -fsSL https://raw.githubusercontent.com/shubhs650/netra-ocr/main/train/gpu/listen.py | python3 -

Paste that line into a terminal of the machine, once after each start of it. The program goes on in the background.
It opens no port: the files come through the machine's own Jupyter server, which asks for the password.

A command NAME.sh in HOME/inbox becomes NAME.taken. What it prints is in NAME.log, and once it has ended, its exit
code is in NAME.code. This file needs nothing but Python's own library, since it comes before everything else.
"""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KEPT = 3600  # seconds that the files of an ended command stay


def listen(inbox: Path):
    at_work = {}
    while True:
        for file in sorted(inbox.glob("*.sh")):
            taken = file.with_suffix(".taken")
            file.rename(taken)
            with open(file.with_suffix(".log"), "wb") as log:
                at_work[taken] = subprocess.Popen(
                    ["bash", taken], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=inbox.parent)
        for taken, process in list(at_work.items()):
            if process.poll() is not None:
                part = taken.with_suffix(".ended")
                part.write_text(f"{process.returncode}\n")
                part.rename(taken.with_suffix(".code"))
                del at_work[taken]
        for code in inbox.glob("*.code"):
            if time.time() - code.stat().st_mtime > KEPT:
                for end in (".taken", ".log", ".code"):
                    code.with_suffix(end).unlink(missing_ok=True)
        time.sleep(0.3)


def main():
    inbox = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/netra") / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    lock = open(f"/tmp/netra-listen-{str(inbox).replace('/', '-')}", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Netra is listening already. You can close this window.")
        return
    for file in inbox.iterdir():  # from before the machine stopped
        shutil.rmtree(file) if file.is_dir() else file.unlink()
    print("Netra is listening. You can close this window.", flush=True)
    if os.fork():
        return
    os.setsid()
    nothing = os.open(os.devnull, os.O_RDWR)
    for stream in range(3):
        os.dup2(nothing, stream)
    listen(inbox)


if __name__ == "__main__":
    main()
