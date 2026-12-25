# Runs on the GPU machine, in the background. Progress goes to leak.log.
cd /content/leak && exec >>leak.log 2>&1
export VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_NO_USAGE_STATS=1
[ -d env ] || { pip install -q uv && uv venv -q --python 3.12 env && uv pip install -q --python env/bin/python vllm==0.35.0; } && echo INSTALLED $SECONDS
nvidia-smi -L
env/bin/python operator_.py && echo OPERATOR $SECONDS && env/bin/python receiver.py && echo RECEIVER $SECONDS && env/bin/python inspect_.py && echo "ALL_DONE $SECONDS" || echo "FAILED $SECONDS"
