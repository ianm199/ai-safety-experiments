#!/bin/bash
# Runs on the GPU machine, in the background. Progress goes to job.log; the last line is JOB_DONE or JOB_FAILED.
cd /content/vllm_audit && exec >job.log 2>&1
trap 'echo JOB_FAILED' ERR
set -eE
pip install -q uv
uv venv -q --python 3.12 env
uv pip install -q --python env/bin/python vllm==0.35.0
echo INSTALLED $SECONDS
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1
P=env/bin/python
$P serve.py models
$P serve.py operator; echo STEP operator $SECONDS
for m in Qwen/Qwen2.5-0.5B-Instruct int4 int8 small-update; do $P serve.py swap $m; echo STEP $m $SECONDS; done
$P serve.py replay; echo STEP replay $SECONDS
$P serve.py onepass; echo STEP onepass $SECONDS
$P -c "import vllm,torch;print('VERSIONS',vllm.__version__,torch.__version__)"
tar czf out.tgz *.json job.log
echo JOB_DONE $SECONDS
