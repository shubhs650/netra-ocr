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
echo "$(nproc) cores, $(free -g | awk 'NR == 2 { print $2 }') GB of memory, $(df -h "$home" | awk 'NR == 2 { print $4 }') free on the volume"
