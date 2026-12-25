#!/bin/bash
# Runs on the GPU machine, in the background. Progress goes to attack.log. Usage: run.sh "<operator|audit|pace> <padded|exact>" ...
cd /content/vllm_audit && exec >>attack.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1 WINDOW=window-3
nvidia-smi -L
[ -d env ] || { pip install -q uv && uv venv -q --python 3.12 env && uv pip install -q --python env/bin/python vllm==0.35.0; } && echo INSTALLED $SECONDS
for job in "$@"; do env/bin/python $job && echo "DONE $job $SECONDS" || echo "FAILED $job $SECONDS"; done
echo ALL_DONE $SECONDS
