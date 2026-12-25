#!/usr/bin/env bash
# Usage: run_tests.sh <python> <weights> <hf dir> <work dir>. Two 2.5 GB models are loaded at a time.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=
"$1" proof/test_field.py
printf '%s\n' honest altered public | xargs -P 2 -I{} "$1" -u proof/test_operator.py "$2" "$3" {} "$4"
cp "$4/public.json" proof/results/
"$1" -u proof/test_verifier.py "$4" proof/results/main.json
