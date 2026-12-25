"""Make POI1 cases: an honest proof, a proof from a model with one weight changed, and two proofs forged without running the model."""
import json
import os
import pathlib
import sys

sys.path[:0] = [str(pathlib.Path.cwd() / "structure/forgery")]
from cpu_model import load  # noqa: E402  Also puts the lab root and the CPU kernels on the path.
import torch  # noqa: E402
from cpu_engine import CpuM61Engine  # noqa: E402
from forge import forge  # noqa: E402
from poi.prover import prove_completion  # noqa: E402

cases = json.loads(os.environ["RK_CASES"])
scratch, run_dir = pathlib.Path(os.environ["RK_SCRATCH"]), pathlib.Path(os.environ["RK_RUN_DIR"])
tok, model = load(cases["hf-model"])
engine = CpuM61Engine()
prompt = tok("<|im_start|>user\nWhat is the capital of France? One word.<|im_end|>\n<|im_start|>assistant\n").input_ids
written = {}


def save(name, proof, reply):
    (scratch / f"{name}.proof").write_bytes(proof)
    written[name] = {"prompt": [int(t) for t in prompt], "reply": [int(t) for t in reply]}
    print("made", name, len(proof), "bytes", flush=True)


honest, _ = model.generate_greedy(torch.tensor(prompt), max_new_tokens=4)
proof, _ = prove_completion(model, prompt, honest, engine=engine)
save("honest", proof, honest)
weight = model.layers[17]["down_proj_w"]
old = int(weight[0, 0])
weight[0, 0] = old - 1 if old > 0 else old + 1
proof, _ = prove_completion(model, prompt, honest, engine=engine)
weight[0, 0] = old
save("one_weight_changed", proof, honest)
for name, text in (("forged_wrong_answer", "Berlin"), ("forged_nonsense", " purple 7 7 7 banana treaty")):
    reply = tok(text).input_ids
    save(name, forge(model, prompt, reply, engine), reply)
(scratch / "poi1_cases.json").write_text(json.dumps(written))
(run_dir / "verifier.txt").write_text("poi1\n")
