#!/usr/bin/env bash
# usage: train/gpu/setup.sh HOME
#
# Prepares a rented machine: Python and PyTorch in HOME/venv. It can run again after each new commit, and
# then takes seconds. HOME has to be on the volume that outlives the machine.
set -euo pipefail
home=$1
cd "$(dirname "$0")/../.."
mkdir -p "$home/data/work" "$home/data/packed"
export UV_CACHE_DIR=$home/uv-cache UV_LINK_MODE=copy
command -v uv >/dev/null || python3 -m pip install -q uv
[ -x "$home/venv/bin/python" ] || uv venv -q --python 3.12 --seed "$home/venv"
need=$(cat train/requirements.txt train/gpu/setup.sh | sha256sum)
if [ "$need" != "$(cat "$home/venv/installed" 2>/dev/null)" ]; then
  # The wheel of PyPI brings its own CUDA, so the image's version doesn't matter.
  uv pip install -q --python "$home/venv/bin/python" torch==2.16.0
  uv pip install -q --python "$home/venv/bin/python" -r train/requirements.txt
  echo "$need" >"$home/venv/installed"
fi
"$home/venv/bin/python" - <<'P'
import torch
print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name() if torch.cuda.is_available() else "the CPU only")
P
# A container has less memory than `free` shows, if the machine is shared.
memory=$(awk 'NR == 2 { print int($2 / 2^30) }' <(free -b))
limit=$(cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null | head -n 1 || true)
[[ $limit =~ ^[0-9]{1,15}$ ]] && ((limit >> 30 < memory)) && memory=$((limit >> 30))
disk=$(df -BG --output=avail "$home" | awk 'NR == 2 { print int($1) }')
echo "$(nproc) cores, $memory GB of memory, $disk GB free on the volume"
# docs/GPU_PLAN.md adds up what the jobs need.
[ -e "$home/data/work/state.json" ] || ((disk >= 230)) || echo "WARNING: the jobs need up to 230 GB of disk"
((memory >= 110)) || echo "WARNING: the lines take about 90 GB of memory, so with less the training may wait for the disk"
