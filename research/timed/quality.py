"""Do random tokens in front of the prompt damage replies? Usage: quality.py <hf dir> <out file>. Ordinary bf16 model, greedy."""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401
import torch
from timed.timed import TimedEntry, bind
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16).eval()
ASK = [("What is the capital of France?", "Paris"), ("What is 17 + 25? Answer with the number only.", "42"),
       ("Which planet is known as the Red Planet?", "Mars"), ("What is the chemical symbol for gold?", "Au"),
       ("Who wrote Romeo and Juliet?", "Shakespeare"), ("How many days are in a leap year?", "366"),
       ("What is the largest ocean on Earth?", "Pacific"), ("Translate 'thank you' into Spanish.", "racias"),
       ("What is 9 times 8? Answer with the number only.", "72"), ("What gas do plants absorb from the air?", "arbon dioxide"),
       ("What is the square root of 144?", "12"), ("In which country is the city of Kyoto?", "Japan")]


def reply(ids):
    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, repetition_penalty=1.0,
                             temperature=None, top_p=None, top_k=None, pad_token_id=151643)
    return tok.decode(out[0][len(ids):], skip_special_tokens=True)


rows = []
for i, (q, want) in enumerate(ASK):
    ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids
    row = {"question": q, "plain": reply(ids)}
    for k in range(3):
        row[f"prefix {k}"] = reply(bind(bytes([k]) * 32, TimedEntry(f"q{i}", "", tuple(ids), (), 24), "prefix")[1])
    row["right"] = [want in row[k] for k in ("plain", "prefix 0", "prefix 1", "prefix 2")]
    row["same words"] = [row[f"prefix {k}"] == row["plain"] for k in range(3)]
    rows.append(row)
res = {"right without prefix": f"{sum(r['right'][0] for r in rows)} of {len(rows)}",
       "right with prefix": f"{sum(sum(r['right'][1:]) for r in rows)} of {3 * len(rows)}",
       "same words as without": f"{sum(sum(r['same words']) for r in rows)} of {3 * len(rows)}", "rows": rows}
pathlib.Path(sys.argv[2]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
print({k: v for k, v in res.items() if k != "rows"})
for r in rows:
    print(r["right"], r["plain"][:60], "|", r["prefix 0"][:60])
