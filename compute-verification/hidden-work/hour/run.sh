#!/bin/bash
# Runs on the GPU machine, in the background. Progress goes to hour.log. Usage: run.sh <folder> <scale> <stretches> <steps> <minutes 0 = skip the scan>
cd /content/hour && exec >>hour.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1 SCALE=$2
[ -d env ] || { pip install -q uv && uv venv -q --python 3.12 env && uv pip install -q --python env/bin/python vllm==0.35.0; } && echo INSTALLED $SECONDS
[ -s scan3.json ] || env/bin/python scan.py scan3.json 64 && echo SCANNED $SECONDS
env/bin/python operator_.py $1 hold && echo SERVED $SECONDS && env/bin/python score.py $1 && env/bin/python rerun.py $1 $3 $4 && echo RERAN $SECONDS
env/bin/python score.py $1 && echo "ALL_DONE $1 $SECONDS" || echo "FAILED $1 $SECONDS"
