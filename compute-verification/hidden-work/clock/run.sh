#!/bin/bash
# Runs on the GPU machine, in the background. Progress goes to attack.log. Usage: run.sh "<out file> [MHz]" ...
cd /content/vllm_audit && exec >attack.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1
nvidia-smi -L; nproc
[ -d env ] || { pip install -q uv && uv venv -q --python 3.12 env && uv pip install -q --python env/bin/python vllm==0.35.0; } && echo INSTALLED $SECONDS
for job in "$@"; do [[ $job == *one* ]] && export SEATS=1 STEPS=480 || unset SEATS STEPS; env/bin/python $([[ $job == scan* ]] && echo scan.py || echo serve_clock.py) $job && echo "DONE $job $SECONDS" || echo "FAILED $job $SECONDS"; done
echo ALL_DONE $SECONDS
