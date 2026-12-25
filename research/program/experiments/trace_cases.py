"""Make cases for the checked-trace verifier with the lab's own operator script: honest replies, and replies from changed models."""
import json
import os
import pathlib
import subprocess
import sys

cases = json.loads(os.environ["RK_CASES"])
env = os.environ | {"OMP_NUM_THREADS": "8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": ""}
jobs = [
    subprocess.Popen([sys.executable, "-u", "proof/test_operator.py", cases["int8-model"], cases["hf-model"], group, os.environ["RK_SCRATCH"]], env=env)
    for group in ("honest", "altered")
]
codes = [job.wait() for job in jobs]
(pathlib.Path(os.environ["RK_RUN_DIR"]) / "verifier.txt").write_text("trace\n")
sys.exit(max(codes))
