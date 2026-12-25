"""Convert a Hugging Face Qwen2.5 checkpoint into the published integer model. Usage: publish.py <hf dir> <out file>"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
from cpu_model import load as load_hf
from replay.weights import publish

src, out = map(pathlib.Path, sys.argv[1:3])
_, model = load_hf(src)
eos = json.loads((src / "generation_config.json").read_text())["eos_token_id"]
print(publish(model, out, eos if isinstance(eos, list) else [eos]))
