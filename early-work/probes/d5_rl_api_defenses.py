#!/usr/bin/env python3
"""
Wave 6 Deep Thread D5: Real GRPO RL Learning Curves under API Prompt-Repetition Caps,
Paraphrased GRPO Evasion, Noisy-Prefix Adaptive Evasion, and API-Side Semantic Clustering Detection.

Part 1 (Real GRPO Learning Curve on Qwen2.5-0.5B-Instruct):
  Task: 2-digit addition with strict tag format ("Example: 14 + 23 -> <ans>37</ans>. Compute {a} + {b}:")
  so base model starts at non-trivial accuracy (~30-60%) and real GRPO steps produce clear accuracy gains!
  Compares 5 compute-matched API regimes (28 steps x 16 rollouts/step = 448 total rollouts each):
    - G=8 unrestricted (2 prompts x 8 rollouts)
    - G=4 cap (4 prompts x 4 rollouts)
    - G=2 cap (8 prompts x 2 rollouts)
    - G=1 exact dedup (16 prompts x 1 rollout, batch-mean REINFORCE baseline)
    - G=8 paraphrased evasion (API sees max exact repeat = 1 via 8 distinct prompt wrappers!)

Part 2 (API-Side Prefill Semantic Embedding Clustering Detector):
  Uses frozen last-layer mean-pooled prompt embeddings (already computed during prefill!).
  Tests W=64 sliding-window top-7 cosine similarity across 5 traffic streams:
    - exact_grpo_g8
    - paraphrased_grpo_g8 (benign rephrasing)
    - noisy_paraphrased_grpo_g8 (adversary prepends 20-word random distractor noise to each rollout!)
    - diverse_user_chat
    - legit_multiturn_coding (8-turn iterative debugging on shared code snippets)
"""
import json
import os
import re
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PARAPHRASE_TEMPLATES = [
    "Example: 12 + 34 = <ans>46</ans>\nCompute {a} + {b} =",
    "Sample: 12 + 34 -> <ans>46</ans>\nAdd {a} + {b} ->",
    "Demo: 12 + 34 gives <ans>46</ans>\nFind {a} + {b} gives",
    "Format: 12 + 34 is <ans>46</ans>\nCalculate {a} + {b} is",
    "Guide: 12 + 34 => <ans>46</ans>\nSum {a} + {b} =>",
    "Ref: 12 + 34 yields <ans>46</ans>\nSolve {a} + {b} yields",
    "Model: 12 + 34 equals <ans>46</ans>\nEvaluate {a} + {b} equals",
    "Pattern: 12 + 34 : <ans>46</ans>\nDetermine {a} + {b} :",
]

DISTRACTORS = [
    "Note: maritime tides follow lunar gravitational harmonics across coastal basins while ignoring unrelated calendar remarks.",
    "Context: alpine conifers shed winter needles during dry spring gusts near glacial moraines far above timberline.",
    "Memo: ceramic glazes shift hue when kiln atmospheres switch from oxidation to reduction at high stoneware temperatures.",
    "Log: migratory warblers navigate nocturnal starfields using geomagnetic cryptochrome receptors across northern latitudes.",
    "Brief: vintage analog synthesizers drift slightly in pitch until oscillator transistors stabilize thermally inside the chassis.",
    "Snippet: coral reefs accrete calcium carbonate skeletons most rapidly in sunlit oligotrophic tropical currents.",
    "Sidebar: medieval astrolabes projected celestial spheres stereographically onto engraved brass plates for latitude sightings.",
    "Footnote: sourdough fermentation balances lactic acid bacteria and wild yeast strains depending on hydration and flour ash.",
]


def make_problem(rng):
    a = int(rng.integers(15, 95))
    b = int(rng.integers(15, 95))
    return a, b, a + b


def score_completion(text, target_ans):
    m = re.search(r"<ans>\s*(-?\d+)\s*</ans>", text)
    if m:
        try:
            return 1.0 if int(m.group(1)) == target_ans else 0.15
        except ValueError:
            return 0.0
    m2 = re.search(r"\b(\d+)\b", text)
    if m2 and int(m2.group(1)) == target_ans:
        return 0.30
    return 0.0


def roc_auc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    return float(wins / (len(pos) * len(neg)))


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[D5 Real GRPO RL Caps + Paraphrase/Noise Evasion + Semantic Clustering] GPU={gpu_name}", flush=True)
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    base_model.eval()
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    eval_rng = np.random.default_rng(999)
    eval_probs = [make_problem(eval_rng) for _ in range(80)]

    @torch.no_grad()
    def eval_model(model):
        model.eval()
        prompts = [PARAPHRASE_TEMPLATES[0].format(a=a, b=b) for a, b, _ in eval_probs]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, max_new_tokens=14, do_sample=False, pad_token_id=tok.pad_token_id)
        comp = gen[:, enc.input_ids.shape[1]:]
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        rewards = [score_completion(t, prob[2]) for t, prob in zip(texts, eval_probs)]
        exact_acc = float(np.mean([1.0 if r == 1.0 else 0.0 for r in rewards]))
        return float(np.mean(rewards)), exact_acc

    base_reward, base_acc = eval_model(base_model)
    print(f"[D5] Base Qwen2.5-0.5B-Instruct eval: reward={base_reward:.3f}, exact_acc={base_acc:.3f}", flush=True)

    regimes = [
        ("G8_unrestricted", 8, False),
        ("G4_cap4", 4, False),
        ("G2_cap2", 2, False),
        ("G1_exact_dedup", 1, False),
        ("G8_paraphrased_evasion", 8, True),
    ]
    n_steps = 28
    rollouts_per_step = 16
    rl_results = {}

    for name, G, paraphrase in regimes:
        base_model.load_state_dict({k: v.to("cuda") for k, v in base_state.items()})
        for p in base_model.parameters():
            p.requires_grad_(False)
        for layer in base_model.model.layers[-8:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in base_model.lm_head.parameters():
            p.requires_grad_(True)

        opt = torch.optim.AdamW([p for p in base_model.parameters() if p.requires_grad], lr=3e-5)
        rng = np.random.default_rng(1234)
        n_groups = rollouts_per_step // G
        step_rewards = []
        exact_dup_counts = []
        t0 = time.perf_counter()

        for _ in range(n_steps):
            prompts, targets = [], []
            for _ in range(n_groups):
                a, b, ans = make_problem(rng)
                for g_idx in range(G):
                    tpl = PARAPHRASE_TEMPLATES[g_idx % len(PARAPHRASE_TEMPLATES)] if paraphrase else PARAPHRASE_TEMPLATES[0]
                    prompts.append(tpl.format(a=a, b=b))
                    targets.append(ans)

            _, counts = np.unique(prompts, return_counts=True)
            exact_dup_counts.append(int(counts.max()))

            base_model.eval()
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            prompt_len = enc.input_ids.shape[1]
            with torch.no_grad():
                gen = base_model.generate(
                    **enc, max_new_tokens=14, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id
                )
            comp_ids = gen[:, prompt_len:]
            texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
            rews = np.array([score_completion(t, ans) for t, ans in zip(texts, targets)], dtype=np.float32)
            step_rewards.append(float(rews.mean()))

            adv = np.zeros_like(rews)
            if G > 1:
                for grp in range(n_groups):
                    sl = slice(grp * G, (grp + 1) * G)
                    g_r = rews[sl]
                    std = float(g_r.std())
                    if std > 1e-6:
                        adv[sl] = (g_r - g_r.mean()) / (std + 1e-6)
            else:
                std = float(rews.std())
                if std > 1e-6:
                    adv = (rews - rews.mean()) / (std + 1e-6)

            base_model.train()
            opt.zero_grad(set_to_none=True)
            attn_mask = (gen != tok.pad_token_id).long()
            out = base_model(input_ids=gen, attention_mask=attn_mask)
            logits = out.logits[:, prompt_len - 1 : -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
            comp_mask = (comp_ids != tok.pad_token_id).float()
            seq_lp = (tok_lp * comp_mask).sum(dim=-1) / comp_mask.sum(dim=-1).clamp(min=1.0)
            adv_t = torch.tensor(adv, device="cuda", dtype=torch.float32)
            loss = -(adv_t * seq_lp).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt.step()

        final_reward, final_acc = eval_model(base_model)
        elapsed = time.perf_counter() - t0
        rl_results[name] = {
            "G": G,
            "paraphrased": paraphrase,
            "api_seen_max_exact_repeat": int(max(exact_dup_counts)),
            "base_eval_reward": round(base_reward, 3),
            "final_eval_reward": round(final_reward, 3),
            "reward_gain": round(final_reward - base_reward, 3),
            "base_eval_acc": round(base_acc, 3),
            "final_eval_acc": round(final_acc, 3),
            "acc_gain": round(final_acc - base_acc, 3),
            "train_reward_curve": [round(x, 3) for x in step_rewards],
            "elapsed_s": round(elapsed, 1),
        }
        print(
            f"[D5 RL] {name:24s} | exact_rep={max(exact_dup_counts)} | "
            f"reward {base_reward:.3f}->{final_reward:.3f} ({final_reward-base_reward:+.3f}) | "
            f"acc {base_acc:.3f}->{final_acc:.3f} ({final_acc-base_acc:+.3f}) | {elapsed:.1f}s",
            flush=True,
        )

    # Part 2: API-Side Prefill Semantic Clustering Detector (including hard noisy-prefix adaptive evasion!)
    base_model.load_state_dict({k: v.to("cuda") for k, v in base_state.items()})
    base_model.eval()

    @torch.no_grad()
    def embed_prompts(prompt_list):
        embs = []
        for i in range(0, len(prompt_list), 16):
            batch = prompt_list[i:i + 16]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            out = base_model.model(**enc)
            h = out.last_hidden_state.float()
            mask = enc.attention_mask.unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled = F.normalize(pooled, dim=-1)
            embs.append(pooled.cpu().numpy())
        return np.vstack(embs)

    def window_cluster_score(embs, top_k=7):
        sim = embs @ embs.T
        np.fill_diagonal(sim, -1.0)
        return float(np.mean(np.sort(sim, axis=1)[:, -top_k:].mean(axis=1)))

    chat_topics = [
        "Explain how photosynthesis converts sunlight into chemical energy in plants.",
        "What are the main differences between TCP and UDP in computer networking?",
        "Write a concise itinerary for a 3-day trip to Kyoto in autumn.",
        "Summarize the causes of the 1929 stock market crash in five bullet points.",
        "How do sourdough starters maintain a stable yeast and bacteria culture?",
        "Compare PostgreSQL B-tree indexes with GIN indexes for JSONB queries.",
        "Why does the sky turn red during sunset according to Rayleigh scattering?",
        "Give me a beginner weightlifting routine for three days a week.",
        "What is the difference between a Roth IRA and a traditional 401(k)?",
        "Explain Bell's theorem and quantum entanglement in plain English.",
        "How does mRNA vaccination trigger an immune response?",
        "Suggest five classic science fiction novels from the 1960s.",
        "Explain how public-key RSA encryption relies on prime factorization.",
        "What makes cast iron skillets hold heat better than aluminum pans?",
        "How do central banks use open market operations to adjust interest rates?",
        "Describe the geological process that formed the Grand Canyon.",
        "What is the time complexity of Dijkstra's algorithm with a binary heap?",
        "Give tips for pruning tomato plants to maximize summer fruit yield.",
        "How does a lithium-ion battery charge and discharge at the anode?",
        "Explain the rules of offside in soccer with a simple diagram description.",
    ]
    coding_bases = [
        "def parse_csv_line(line: str) -> list[str]:\n    out, cur, in_q = [], [], False\n    for ch in line:\n        if ch == '\"': in_q = not in_q\n",
        "async function fetchWithRetry(url, retries = 3) {\n  for (let i = 0; i < retries; i++) {\n    const res = await fetch(url);\n",
        "SELECT u.id, COUNT(o.id) AS orders FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.created_at > NOW() - INTERVAL '30 days'",
        "struct RingBuffer<T, const N: usize> { buf: [Option<T>; N], head: usize, tail: usize }",
        "func workerPool(ctx context.Context, jobs <-chan Job, n int) error {\n    g, ctx := errgroup.WithContext(ctx)\n",
        "class LRUCache:\n    def __init__(self, cap: int): self.cap = cap; self.od = OrderedDict()\n",
        "kernel void matmul_tiled(const float* A, const float* B, float* C, int N) {\n    __shared__ float tileA[16][16];\n",
        "resource \"aws_s3_bucket\" \"logs\" { bucket = \"prod-audit-logs\" force_destroy = false }",
    ]
    coding_turns = [
        "Turn 1: Fix the edge case when input is empty in:\n",
        "Turn 2: Now add unit tests covering escaped quotes or timeouts for:\n",
        "Turn 3: Refactor this to avoid allocations in the hot loop:\n",
        "Turn 4: Why does this fail under concurrent access? Debug:\n",
        "Turn 5: Add structured logging and error wrapping to:\n",
        "Turn 6: Convert this to handle streaming chunks instead of full buffers:\n",
        "Turn 7: Optimize memory layout and benchmark:\n",
        "Turn 8: Write concise docstrings and type annotations for:\n",
    ]

    det_rng = np.random.default_rng(777)
    n_win = 20
    scores_by_class = {
        "exact_grpo_g8": [],
        "paraphrased_grpo_g8": [],
        "noisy_paraphrased_grpo_g8": [],
        "diverse_chat": [],
        "legit_multiturn_coding": [],
    }
    for _ in range(n_win):
        p_ex, p_pa, p_no = [], [], []
        for _ in range(8):
            a, b, _ = make_problem(det_rng)
            for g in range(8):
                p_ex.append(PARAPHRASE_TEMPLATES[0].format(a=a, b=b))
                p_pa.append(PARAPHRASE_TEMPLATES[g].format(a=a, b=b))
                p_no.append(f"{DISTRACTORS[g]} {PARAPHRASE_TEMPLATES[g].format(a=a, b=b)}")
        scores_by_class["exact_grpo_g8"].append(window_cluster_score(embed_prompts(p_ex)))
        scores_by_class["paraphrased_grpo_g8"].append(window_cluster_score(embed_prompts(p_pa)))
        scores_by_class["noisy_paraphrased_grpo_g8"].append(window_cluster_score(embed_prompts(p_no)))

        p_ch = [
            f"{chat_topics[int(det_rng.integers(0, len(chat_topics)))]} Context #{int(det_rng.integers(1000, 9999))}: focus on aspect {int(det_rng.integers(1, 50))}."
            for _ in range(64)
        ]
        scores_by_class["diverse_chat"].append(window_cluster_score(embed_prompts(p_ch)))

        p_cd = []
        for b_idx in range(8):
            snip = coding_bases[b_idx]
            salt = int(det_rng.integers(10, 999))
            for t_idx in range(8):
                p_cd.append(f"{coding_turns[t_idx]}// session {salt}\n{snip}")
        scores_by_class["legit_multiturn_coding"].append(window_cluster_score(embed_prompts(p_cd)))

    det_summary = {
        cls: {
            "mean_top7_cos": round(float(np.mean(v)), 4),
            "min_top7_cos": round(float(np.min(v)), 4),
            "max_top7_cos": round(float(np.max(v)), 4),
        }
        for cls, v in scores_by_class.items()
    }
    auc_para_vs_chat = roc_auc([0] * n_win + [1] * n_win, scores_by_class["diverse_chat"] + scores_by_class["paraphrased_grpo_g8"])
    auc_para_vs_coding = roc_auc([0] * n_win + [1] * n_win, scores_by_class["legit_multiturn_coding"] + scores_by_class["paraphrased_grpo_g8"])
    auc_noisy_vs_chat = roc_auc([0] * n_win + [1] * n_win, scores_by_class["diverse_chat"] + scores_by_class["noisy_paraphrased_grpo_g8"])
    auc_noisy_vs_coding = roc_auc([0] * n_win + [1] * n_win, scores_by_class["legit_multiturn_coding"] + scores_by_class["noisy_paraphrased_grpo_g8"])
    print(f"[D5 Semantic Detector] stats={det_summary}", flush=True)
    print(
        f"[D5 AUCs] para_vs_chat={auc_para_vs_chat:.3f} | para_vs_coding={auc_para_vs_coding:.3f} | "
        f"noisy_vs_chat={auc_noisy_vs_chat:.3f} | noisy_vs_coding={auc_noisy_vs_coding:.3f}",
        flush=True,
    )

    out = {
        "gpu": gpu_name,
        "model": model_id,
        "rl_curves": rl_results,
        "semantic_detector": {
            "window_size": 64,
            "top_k": 7,
            "class_scores": det_summary,
            "auc_paraphrased_grpo_vs_diverse_chat": round(auc_para_vs_chat, 3),
            "auc_paraphrased_grpo_vs_multiturn_coding": round(auc_para_vs_coding, 3),
            "auc_noisy_paraphrased_grpo_vs_diverse_chat": round(auc_noisy_vs_chat, 3),
            "auc_noisy_paraphrased_grpo_vs_multiturn_coding": round(auc_noisy_vs_coding, 3),
        },
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("D5_DONE", flush=True)


if __name__ == "__main__":
    main()
