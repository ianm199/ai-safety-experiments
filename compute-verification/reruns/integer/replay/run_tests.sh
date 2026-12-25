#!/usr/bin/env bash
# Usage: run_tests.sh <python> <weights> <hf dir>. Each group loads its own 2.5 GB copy, so two run at a time.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=
printf '%s\n' replies log model:0 model:1 model:2 model:3 model:4 |
  xargs -P 2 -I{} sh -c '"$0" replay/test_replay.py "$1" "$2" {} replay/results || { echo "FAILED {}"; exit 1; }' "$1" "$2" "$3"
