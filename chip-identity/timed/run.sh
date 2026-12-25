#!/bin/bash
# Runs on the GPU machine, in the background. Progress goes to run.log.
cd /content/t && exec >run.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1
for w in ${@:-first rerun changed}; do env/bin/python timed.py $w && echo "DONE $w $SECONDS" || echo "FAILED $w $SECONDS"; done
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,driver_version --format=csv
echo ALL_DONE $SECONDS
