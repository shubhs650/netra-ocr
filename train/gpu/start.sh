#!/usr/bin/env bash
# usage: train/gpu/start.sh HOME [supervise.py's options]
#
# Starts the jobs of HOME/data/work/plan.toml, or of train/gpu/plan.toml if that isn't there yet, and returns
# at once. If they are at work already, it only says so. When all is done, a Runpod machine stops itself. Never
# more than 60 hours go by, over all starts, unless --hours says so.
set -euo pipefail
home=$1
shift
cd "$(dirname "$0")/../.."
export NETRA_DATA=$home/data PATH=$home/venv/bin:$PATH NUMBA_CACHE_DIR=/tmp/numba OPENCV_LOG_LEVEL=ERROR
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
work=$NETRA_DATA/work
mkdir -p "$work"
if [ -f "$work/pid" ] && kill -0 "$(cat "$work/pid")" 2>/dev/null; then
  echo "at work already, as process $(cat "$work/pid")"
  exit 0
fi
[ -f "$work/plan.toml" ] || cp train/gpu/plan.toml "$work/plan.toml"
# A container sees all cores of its machine, and may use only some. The training's own threads need three of these.
cores=$(nproc)
read -r most each < <(cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_{quota,period}_us 2>/dev/null | xargs) || true
[[ ${most:-} =~ ^[0-9]+$ ]] && ((most / each < cores)) && cores=$((most / each))
end=(--hours 60 --cores $((cores > 6 ? cores - 3 : cores)))
[ -n "${RUNPOD_POD_ID:-}" ] && end+=(--at-end train/gpu/end.sh)
setsid nohup python train/gpu/supervise.py "$work/plan.toml" --work "$work" "${end[@]}" "$@" >>"$work/supervise.log" 2>&1 </dev/null &
echo $! >"$work/pid"
sleep 2
tail -n 5 "$work/supervise.log"
