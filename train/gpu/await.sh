#!/usr/bin/env bash
# usage: train/gpu/await.sh FILE
#
# Waits until FILE is there. It says so every 10 minutes, so that supervise.py doesn't take the job for one that hangs
# while the upload takes hours.
set -euo pipefail
for ((i = 0; ; i++)); do
  [ -e "$1" ] && exit 0
  ((i % 120)) || echo "$(date '+%Y-%m-%d %H:%M:%S') waiting for $1"
  sleep 5
done
