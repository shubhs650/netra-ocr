#!/usr/bin/env bash
# usage: train/gpu/end.sh
#
# Stops this Runpod machine, so that it costs nothing but its disk. The files in /workspace stay.
set -uo pipefail
runpodctl pod stop "$RUNPOD_POD_ID" && exit
runpodctl stop pod "$RUNPOD_POD_ID" && exit # older versions
curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" -d '{"action":"stop"}'
