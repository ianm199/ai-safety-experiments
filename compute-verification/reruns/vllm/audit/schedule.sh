#!/bin/bash
# Runs on the GPU machine, in the background: rerun a schedule recorded on another machine. Progress goes to sched.log.
cd /content/vllm_audit && exec >sched.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1
nvidia-smi -L
pip install -q uv && uv venv -q --python 3.12 env && uv pip install -q --python env/bin/python vllm==0.35.0 && echo INSTALLED $SECONDS
env/bin/python schedule.py second && DEFAULTS=1 env/bin/python schedule.py second && echo SCHED_DONE $SECONDS || echo SCHED_FAILED $SECONDS
