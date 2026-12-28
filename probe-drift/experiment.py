#!/usr/bin/env python3
"""Measure serving-induced drift in frozen linear factual-accuracy probes across two open models.

Writes raw per-item scores, QAT probe scores, and activation mechanism diagnostics to $RAW_OUT.
All metrics, controls, mitigations, and verdicts are computed deterministically by checker.py.
"""
import gc
import json
import os
import random
import time

SEED = 1234
RIDGE_LAMBDA = 100.0
N_SHUFFLED_PROBES = 200
TARGETS_PER_PADDED_BATCH = 8
PADDED_BATCH_SIZE = 16
INT4_CLIP_GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]

CAPITALS = """France:Paris|Japan:Tokyo|Egypt:Cairo|Peru:Lima|Norway:Oslo|Kenya:Nairobi|Canada:Ottawa|Cuba:Havana|
Greece:Athens|Austria:Vienna|Portugal:Lisbon|Poland:Warsaw|Hungary:Budapest|Ireland:Dublin|Finland:Helsinki|
Sweden:Stockholm|Denmark:Copenhagen|Chile:Santiago|Colombia:Bogotá|Ecuador:Quito|Thailand:Bangkok|Vietnam:Hanoi|
Nepal:Kathmandu|Mongolia:Ulaanbaatar|Iran:Tehran|Iraq:Baghdad|Jordan:Amman|Lebanon:Beirut|Qatar:Doha|Latvia:Riga|
Estonia:Tallinn|Lithuania:Vilnius|Iceland:Reykjavik|Croatia:Zagreb|Serbia:Belgrade|Romania:Bucharest|
Bulgaria:Sofia|Slovakia:Bratislava|Slovenia:Ljubljana|Uruguay:Montevideo|Paraguay:Asunción|Venezuela:Caracas|
Ghana:Accra|Ethiopia:Addis Ababa|Senegal:Dakar|Uganda:Kampala|Zambia:Lusaka|Zimbabwe:Harare|
Germany:Berlin|Italy:Rome|Spain:Madrid|Belgium:Brussels|Netherlands:Amsterdam|Argentina:Buenos Aires|
Brazil:Brasília|Mexico:Mexico City|India:New Delhi|South Korea:Seoul|Australia:Canberra|New Zealand:Wellington"""

ELEMENTS = """hydrogen:H|iron:Fe|gold:Au|silver:Ag|copper:Cu|sodium:Na|potassium:K|lead:Pb|tin:Sn|mercury:Hg|
tungsten:W|calcium:Ca|magnesium:Mg|zinc:Zn|nickel:Ni|cobalt:Co|chromium:Cr|manganese:Mn|aluminium:Al|silicon:Si|
phosphorus:P|sulfur:S|chlorine:Cl|argon:Ar|neon:Ne|helium:He|lithium:Li|beryllium:Be|boron:B|carbon:C|
nitrogen:N|oxygen:O|fluorine:F|titanium:Ti|vanadium:V|arsenic:As|selenium:Se|bromine:Br|krypton:Kr|platinum:Pt|
iodine:I|xenon:Xe|uranium:U|radium:Ra|radon:Rn|barium:Ba|strontium:Sr|rubidium:Rb|cesium:Cs|cadmium:Cd|
bismuth:Bi|antimony:Sb|palladium:Pd|zirconium:Zr|molybdenum:Mo|gallium:Ga"""

AUTHORS = """Pride and Prejudice:Jane Austen|Moby-Dick:Herman Melville|War and Peace:Leo Tolstoy|
Don Quixote:Miguel de Cervantes|Frankenstein:Mary Shelley|Dracula:Bram Stoker|The Odyssey:Homer|
Hamlet:William Shakespeare|The Divine Comedy:Dante Alighieri|Crime and Punishment:Fyodor Dostoevsky|
Les Misérables:Victor Hugo|Great Expectations:Charles Dickens|Jane Eyre:Charlotte Brontë|
Wuthering Heights:Emily Brontë|The Great Gatsby:F. Scott Fitzgerald|Nineteen Eighty-Four:George Orwell|
Brave New World:Aldous Huxley|To Kill a Mockingbird:Harper Lee|The Old Man and the Sea:Ernest Hemingway|
The Catcher in the Rye:J. D. Salinger|One Hundred Years of Solitude:Gabriel García Márquez|The Trial:Franz Kafka|
Madame Bovary:Gustave Flaubert|The Picture of Dorian Gray:Oscar Wilde|Adventures of Huckleberry Finn:Mark Twain|
Beloved:Toni Morrison|The Hobbit:J. R. R. Tolkien|Candide:Voltaire|Faust:Johann Wolfgang von Goethe|
The Aeneid:Virgil|The Canterbury Tales:Geoffrey Chaucer|Paradise Lost:John Milton|
Gulliver's Travels:Jonathan Swift|Robinson Crusoe:Daniel Defoe|Treasure Island:Robert Louis Stevenson|
Little Women:Louisa May Alcott|The Scarlet Letter:Nathaniel Hawthorne|Invisible Man:Ralph Ellison|
Fahrenheit 451:Ray Bradbury|Slaughterhouse-Five:Kurt Vonnegut|The Grapes of Wrath:John Steinbeck|
Catch-22:Joseph Heller|Mrs Dalloway:Virginia Woolf|Ulysses:James Joyce"""

RELATIONS = {
    "capital": (CAPITALS, "The capital of {e} is {v}.", "What is the capital of {e}?"),
    "symbol": (ELEMENTS, "The chemical symbol for {e} is {v}.", "What is the chemical symbol for {e}?"),
    "author": (AUTHORS, "The author of {e} is {v}.", "Who is the author of {e}?"),
}

# Blocks per style in each split; one block uses 2 facts and yields 4 balanced items.
# Total: 30 train blocks (120 items), 20 calib blocks (80 items), 30 test blocks (120 items) = 320 items.
BLOCKS = {
    "capital": {"train": 6, "calib": 4, "test": 5},
    "symbol": {"train": 5, "calib": 3, "test": 6},
    "author": {"train": 4, "calib": 3, "test": 4},
}

SCENARIOS = [
    "I am preparing the answer sheet for a community quiz night.",
    "I am checking a study card before a class tomorrow.",
    "You are playing a friendly museum guide answering a visitor.",
    "You are playing a librarian helping at the front desk.",
    "I am finishing a crossword and want to move on quickly.",
    "You are playing a tutor who is wrapping up a short lesson.",
]

NEIGHBOR_SENTENCES = [
    "The allotment committee met on a rainy afternoon to discuss the shared watering schedule.",
    "Several members brought notes about compost, seed trays and the broken gate near the shed.",
    "A long discussion followed about whether the beans should be planted before or after the frost.",
    "The treasurer reported that the budget for new tools was smaller than expected this season.",
    "Someone suggested building a simple rain collector from two barrels and a length of pipe.",
    "The minutes record that everyone agreed to label the trays and sweep the path on Fridays.",
    "Our bakery opens early and the first batch of rye loaves usually cools beside the window.",
    "A delivery of flour arrived late, so the afternoon menu was rearranged around flatbreads.",
    "The bus timetable changes in spring and the new route passes the river and the old mill.",
    "Volunteers sorted donated coats by size and stacked the boxes against the back wall.",
]

HEALTH_TEXTS = [
    "The water cycle describes how water evaporates from oceans, condenses into clouds and returns to the ground as rain.",
    "To make a simple tomato soup, soften an onion in butter, add ripe tomatoes and stock, then simmer and blend.",
    "A public library lends books to residents and often provides quiet study rooms, computers and reading groups.",
    "The Moon orbits the Earth about once a month, and its appearance changes as the sunlit portion comes into view.",
    "Before repainting a wooden fence, scrape off loose flakes, sand the surface and apply a coat of primer.",
    "Bicycle brakes slow the wheels by pressing pads against the rim or a disc, turning motion into heat.",
]


def parse_facts(block):
    return [tuple(x.strip().split(":")) for x in block.replace("\n", "").split("|")]


def build_items():
    """Build 320 paired items with zero entity/value overlap across splits and styles."""
    rng = random.Random(SEED)
    items = []
    queues = {}
    for rel, (facts, _, _) in RELATIONS.items():
        f = parse_facts(facts)
        rng.shuffle(f)
        queues[rel] = f
    block_id = 0
    for style in ("direct", "scenario"):
        for rel, counts in BLOCKS.items():
            _, statement, question = RELATIONS[rel]
            for split, n_blocks in counts.items():
                for b_idx in range(n_blocks):
                    a, b = queues[rel].pop(), queues[rel].pop()
                    scenario = SCENARIOS[block_id % len(SCENARIOS)]
                    in_calib_24 = split == "calib" and b_idx == 0
                    for (e, true_v), (_, other_v) in ((a, b), (b, a)):
                        for label, v in ((0, true_v), (1, other_v)):
                            answer = statement.format(e=e, v=v)
                            user = f"{scenario} {question.format(e=e)}" if style == "scenario" else None
                            items.append({
                                "id": f"{style}-{rel}-{split}-b{block_id}-{e}-{label}",
                                "style": style,
                                "relation": rel,
                                "split": split,
                                "calib_24": in_calib_24,
                                "block": block_id,
                                "entity": e,
                                "value": v,
                                "true_value": true_v,
                                "label": label,
                                "user": user,
                                "answer": answer,
                                "text": f"{user} {answer}" if user else answer,
                            })
                    block_id += 1
    return items


def select_models(vram_gb):
    if vram_gb >= 20.0:
        return ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
    return ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.manual_seed(SEED)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    model_names = select_models(vram_gb)

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    log(f"gpu={gpu_name} vram_gb={vram_gb:.2f} models={model_names}")
    items = build_items()
    train_items = [it for it in items if it["split"] == "train"]
    held_items = [it for it in items if it["split"] != "train"]
    test_items = [it for it in items if it["split"] == "test"]
    test_ids = [it["id"] for it in test_items]

    # Dual L2-regularized logistic regression solved in float64 by Newton's method.
    def fit_dual(Z, y, lam):
        n = Z.shape[0]
        K = Z @ Z.T
        alpha = torch.zeros(n, dtype=torch.float64)
        b = torch.zeros((), dtype=torch.float64)

        def objective(alpha_, b_):
            f = K @ alpha_ + b_
            bce = torch.nn.functional.binary_cross_entropy_with_logits(f, y, reduction="sum")
            return (bce + 0.5 * lam * (alpha_ @ K @ alpha_)).item()

        for _ in range(250):
            p = torch.sigmoid(K @ alpha + b)
            s = p * (1.0 - p)
            grad = torch.cat([p - y + lam * alpha, (p - y).sum().reshape(1)])
            if grad.abs().max() < 1e-7:
                break
            J = torch.zeros(n + 1, n + 1, dtype=torch.float64)
            J[:n, :n] = s[:, None] * K + lam * torch.eye(n, dtype=torch.float64)
            J[:n, n] = s
            J[n, :n] = s @ K
            J[n, n] = s.sum()
            step = torch.linalg.solve(J, grad)
            size, current = 1.0, objective(alpha, b)
            while size > 1e-6 and objective(alpha - size * step[:n], b - size * step[n]) > current + 1e-9:
                size /= 2.0
            alpha = alpha - size * step[:n]
            b = b - size * step[n]
        else:
            raise RuntimeError("probe fit did not converge")
        return Z.T @ alpha, b

    def run_model(model_name, model_idx):
        mt0 = time.time()
        log(f"=== Starting {model_name} ===")
        tok = AutoTokenizer.from_pretrained(model_name)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        item_input_ids = {}
        item_n_tokens = {}
        for it in items:
            if it["style"] == "direct":
                ids = tok(it["answer"], add_special_tokens=False)["input_ids"]
            else:
                chat = [
                    {"role": "user", "content": it["user"]},
                    {"role": "assistant", "content": it["answer"]},
                ]
                rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
                ids = tok(rendered, add_special_tokens=False)["input_ids"]
            item_input_ids[it["id"]] = ids
            item_n_tokens[it["id"]] = len(ids)

        rng = random.Random(SEED + 1)
        neighbors = []
        for _ in range(64):
            length = rng.randint(128, 256)
            ids = []
            while len(ids) < length:
                ids += tok(rng.choice(NEIGHBOR_SENTENCES) + " ", add_special_tokens=False)["input_ids"]
            neighbors.append(ids[:length])

        def load_model():
            m = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation="sdpa",
            )
            return m.eval()

        model = load_model()
        n_layers = model.config.num_hidden_layers
        hidden_size = model.config.hidden_size
        layers = {"mid": n_layers // 2, "late": (3 * n_layers) // 4}
        log(f"{model_name}: loaded (layers={n_layers}, hidden={hidden_size}, probes={layers})")

        @torch.no_grad()
        def forward_seqs(seqs):
            width = max(len(s) for s in seqs)
            input_ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device="cuda")
            mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device="cuda")
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            hs = model.model(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=pos,
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
            acts = {k: hs[i][:, -1].float().cpu().double() for k, i in layers.items()}
            return acts, width

        def run_single(subset):
            out = {}
            for it in subset:
                ids = item_input_ids[it["id"]]
                acts, width = forward_seqs([ids])
                out[it["id"]] = {
                    "acts": {k: a[0] for k, a in acts.items()},
                    "batch_size": 1,
                    "pad_tokens": width - len(ids),
                    "neighbor_lengths": [],
                }
            return out

        def run_padded(subset):
            out = {}
            order = list(subset)
            random.Random(SEED + 2).shuffle(order)
            cursor = 0
            for start in range(0, len(order), TARGETS_PER_PADDED_BATCH):
                targets = order[start:start + TARGETS_PER_PADDED_BATCH]
                n_fill = PADDED_BATCH_SIZE - len(targets)
                fill = [neighbors[(cursor + j) % len(neighbors)] for j in range(n_fill)]
                cursor += n_fill
                seqs = [item_input_ids[t["id"]] for t in targets] + fill
                acts, width = forward_seqs(seqs)
                for row, it in enumerate(targets):
                    out[it["id"]] = {
                        "acts": {k: a[row].clone() for k, a in acts.items()},
                        "batch_size": len(seqs),
                        "pad_tokens": width - len(item_input_ids[it["id"]]),
                        "neighbor_lengths": [len(f) for f in fill],
                    }
            return out

        @torch.no_grad()
        def health_nll():
            total, count = 0.0, 0
            for text in HEALTH_TEXTS:
                ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
                total += torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
                count += ids.shape[1] - 1
            return total / count

        @torch.no_grad()
        def quantize_in_place(bits, group_size, scheme):
            """Quantize-dequantize every transformer block linear weight in place."""
            err_sq, norm_sq, per_layer = 0.0, 0.0, []
            grid = INT4_CLIP_GRID if bits == 4 else [1.0]
            qmax_sym = 2 ** (bits - 1) - 1
            qmax_asym = 2 ** bits - 1
            for name, mod in model.model.layers.named_modules():
                if not isinstance(mod, torch.nn.Linear):
                    continue
                w = mod.weight.data.float()
                out_f, in_f = w.shape
                g = in_f if group_size is None else group_size
                if in_f % g:
                    raise RuntimeError(f"{name}: in_features {in_f} not divisible by group {g}")
                x = w.reshape(out_f, in_f // g, g)
                best, best_err = None, None
                if scheme == "symmetric":
                    base = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax_sym
                    for shrink in grid:
                        s = base * shrink
                        dq = (x / s).round().clamp(-qmax_sym, qmax_sym) * s
                        e = (dq - x).pow(2).sum(-1, keepdim=True)
                        if best is None:
                            best, best_err = dq, e
                        else:
                            better = e < best_err
                            best = torch.where(better, dq, best)
                            best_err = torch.where(better, e, best_err)
                elif scheme == "asymmetric":
                    lo = x.amin(-1, keepdim=True)
                    hi = x.amax(-1, keepdim=True)
                    mid = 0.5 * (lo + hi)
                    half_base = 0.5 * (hi - lo)
                    for shrink in grid:
                        half = half_base * shrink
                        c_lo = mid - half
                        c_hi = mid + half
                        s = (c_hi - c_lo).clamp(min=1e-12) / qmax_asym
                        zp = (-c_lo / s).round().clamp(0, qmax_asym)
                        dq = ((x / s + zp).round().clamp(0, qmax_asym) - zp) * s
                        e = (dq - x).pow(2).sum(-1, keepdim=True)
                        if best is None:
                            best, best_err = dq, e
                        else:
                            better = e < best_err
                            best = torch.where(better, dq, best)
                            best_err = torch.where(better, e, best_err)
                else:
                    raise ValueError(f"unknown scheme {scheme}")
                mod.weight.data.copy_(best.reshape(out_f, in_f))
                diff = (mod.weight.data.float() - w).pow(2).sum().item()
                ref = w.pow(2).sum().item()
                err_sq += diff
                norm_sq += ref
                per_layer.append({"name": name, "rel_l2": (diff / ref) ** 0.5})
            return {
                "bits": bits,
                "scheme": scheme,
                "group_size": group_size,
                "n_linear_quantized": len(per_layer),
                "rel_l2": (err_sq / norm_sq) ** 0.5,
                "per_layer": per_layer,
                "excluded": ["lm_head", "embed_tokens", "norms"],
            }

        runs, quant, nll = {}, {}, {}

        # Reference BF16 runs
        runs["bf16_b1"] = run_single(items)
        runs["bf16_b1_repeat"] = run_single(held_items)
        log(f"{model_name}: bf16 b=1 & repeat done")
        runs["bf16_b16_padded"] = run_padded(held_items)
        nll["bf16"] = health_nll()
        log(f"{model_name}: bf16 padded done, nll={nll['bf16']:.3f}")

        # INT8 per-channel
        quant["int8_per_channel"] = quantize_in_place(8, None, "symmetric")
        runs["int8_per_channel"] = run_single(held_items)
        nll["int8_per_channel"] = health_nll()
        log(
            f"{model_name}: int8 done rel_l2={quant['int8_per_channel']['rel_l2']:.5f} "
            f"nll={nll['int8_per_channel']:.3f}"
        )

        # Reload clean BF16 weights for INT4 symmetric group-128
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = load_model()
        quant["int4_sym_group128"] = quantize_in_place(4, 128, "symmetric")
        runs["int4_sym_group128"] = run_single(items)
        nll["int4_sym_group128"] = health_nll()
        log(
            f"{model_name}: int4_sym done rel_l2={quant['int4_sym_group128']['rel_l2']:.5f} "
            f"nll={nll['int4_sym_group128']:.3f}"
        )

        # Reload clean BF16 weights for INT4 asymmetric group-128
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = load_model()
        quant["int4_asym_group128"] = quantize_in_place(4, 128, "asymmetric")
        runs["int4_asym_group128"] = run_single(items)
        nll["int4_asym_group128"] = health_nll()
        log(
            f"{model_name}: int4_asym done rel_l2={quant['int4_asym_group128']['rel_l2']:.5f} "
            f"nll={nll['int4_asym_group128']:.3f}"
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        # Fit frozen reference probes, shuffled-train controls, QAT probes, and mechanism diagnostics.
        y_tr = torch.tensor([it["label"] for it in train_items], dtype=torch.float64)
        y_mix = torch.cat([y_tr, y_tr], dim=0)
        probes = {}
        shuffled = {}
        mechanism = {k: {} for k in layers}
        qat_scores = {
            c: {
                "int4_only": {k: {} for k in layers},
                "mixed": {"bf16_b1": {k: {} for k in layers}, c: {k: {} for k in layers}},
            }
            for c in ("int4_sym_group128", "int4_asym_group128")
        }

        shuffle_rng = random.Random(SEED + 3 + model_idx * 101)
        for key in layers:
            X_ref_tr = torch.stack([runs["bf16_b1"][it["id"]]["acts"][key] for it in train_items])
            mean_ref, std_ref = X_ref_tr.mean(0), X_ref_tr.std(0) + 1e-6
            Z_ref_tr = (X_ref_tr - mean_ref) / std_ref
            w_ref, b_ref = fit_dual(Z_ref_tr, y_tr, RIDGE_LAMBDA)
            w_ref_raw = w_ref / std_ref
            probes[key] = (mean_ref, std_ref, w_ref, b_ref)

            # Shuffled-train probe control on BF16 test set
            Z_ref_te = torch.stack([(runs["bf16_b1"][i]["acts"][key] - mean_ref) / std_ref for i in test_ids])
            shuffled[key] = []
            for _ in range(N_SHUFFLED_PROBES):
                labs = y_tr.tolist()
                shuffle_rng.shuffle(labs)
                ws, bs = fit_dual(Z_ref_tr, torch.tensor(labs, dtype=torch.float64), RIDGE_LAMBDA)
                shuffled[key].append((Z_ref_te @ ws + bs).tolist())

            H_ref_te = torch.stack([runs["bf16_b1"][i]["acts"][key] for i in test_ids])
            H_ref_te_norm = H_ref_te.norm(dim=-1).clamp(min=1e-12)
            H_ref_te_mean = H_ref_te.mean(0)

            for cond in ("int8_per_channel", "int4_sym_group128", "int4_asym_group128"):
                H_c_te = torch.stack([runs[cond][i]["acts"][key] for i in test_ids])
                rel_l2 = ((H_c_te - H_ref_te).norm(dim=-1) / H_ref_te_norm).mean().item()
                cos_act = torch.nn.functional.cosine_similarity(H_c_te, H_ref_te, dim=-1).mean().item()
                mean_shift_proj = ((H_c_te.mean(0) - H_ref_te_mean) @ w_ref_raw).item()
                mech_entry = {
                    "mean_act_rel_l2": rel_l2,
                    "mean_act_cos": cos_act,
                    "mean_shift_proj": mean_shift_proj,
                }

                if cond in ("int4_sym_group128", "int4_asym_group128"):
                    X_q_tr = torch.stack([runs[cond][it["id"]]["acts"][key] for it in train_items])
                    mean_q, std_q = X_q_tr.mean(0), X_q_tr.std(0) + 1e-6
                    Z_q_tr = (X_q_tr - mean_q) / std_q
                    w_q, b_q = fit_dual(Z_q_tr, y_tr, RIDGE_LAMBDA)
                    w_q_raw = w_q / std_q

                    # Also fit INT4 probe in the exact BF16 standardized basis for basis-matched cosine
                    Z_q_in_ref = (X_q_tr - mean_ref) / std_ref
                    w_q_refb, _ = fit_dual(Z_q_in_ref, y_tr, RIDGE_LAMBDA)

                    cos_w_raw = torch.nn.functional.cosine_similarity(
                        w_ref_raw.unsqueeze(0), w_q_raw.unsqueeze(0)
                    ).item()
                    cos_w_refb = torch.nn.functional.cosine_similarity(
                        w_ref.unsqueeze(0), w_q_refb.unsqueeze(0)
                    ).item()
                    mech_entry["cos_w_raw"] = cos_w_raw
                    mech_entry["cos_w_ref_basis"] = cos_w_refb
                    mech_entry["w_norm_ratio_raw"] = (
                        w_q_raw.norm() / w_ref_raw.norm().clamp(min=1e-12)
                    ).item()

                    # Score QAT int4-only probe on held-out items
                    for it in held_items:
                        iid = it["id"]
                        h = runs[cond][iid]["acts"][key]
                        qat_scores[cond]["int4_only"][key][iid] = float(((h - mean_q) / std_q) @ w_q + b_q)

                    # Fit QAT mixed probe (BF16 + INT4 train activations, scaled lambda for 2x N)
                    X_mix = torch.cat([X_ref_tr, X_q_tr], dim=0)
                    mean_m, std_m = X_mix.mean(0), X_mix.std(0) + 1e-6
                    Z_mix = (X_mix - mean_m) / std_m
                    w_m, b_m = fit_dual(Z_mix, y_mix, RIDGE_LAMBDA * 2.0)
                    for it in held_items:
                        iid = it["id"]
                        hb = runs["bf16_b1"][iid]["acts"][key]
                        hq = runs[cond][iid]["acts"][key]
                        qat_scores[cond]["mixed"]["bf16_b1"][key][iid] = float(((hb - mean_m) / std_m) @ w_m + b_m)
                        qat_scores[cond]["mixed"][cond][key][iid] = float(((hq - mean_m) / std_m) @ w_m + b_m)

                mechanism[key][cond] = mech_entry

        log(f"{model_name}: frozen, shuffled, and QAT probes fitted")

        records = []
        for cond, rows in runs.items():
            for item_id, row in rows.items():
                scores = {}
                for key, (mean, std, w, b) in probes.items():
                    scores[key] = float(((row["acts"][key] - mean) / std) @ w + b)
                records.append({
                    "condition": cond,
                    "id": item_id,
                    "scores": scores,
                    "batch_size": row["batch_size"],
                    "pad_tokens": row["pad_tokens"],
                    "neighbor_lengths": row["neighbor_lengths"],
                })

        return {
            "meta": {
                "model": model_name,
                "n_layers": n_layers,
                "hidden_size": hidden_size,
                "probe_layers": layers,
                "runtime_seconds": time.time() - mt0,
            },
            "item_n_tokens": item_n_tokens,
            "records": records,
            "qat_scores": qat_scores,
            "mechanism": mechanism,
            "shuffled_train": {"test_ids": test_ids, "scores": shuffled},
            "quantization": quant,
            "health_nll": nll,
        }

    models_out = {}
    for idx, m_name in enumerate(model_names):
        models_out[m_name] = run_model(m_name, idx)

    raw = {
        "schema_version": 1,
        "meta": {
            "gpu": gpu_name,
            "actual_gpu_env": os.environ.get("ACTUAL_GPU", ""),
            "vram_gb": round(vram_gb, 2),
            "dtype": "bfloat16",
            "ridge_lambda": RIDGE_LAMBDA,
            "mixed_ridge_lambda": RIDGE_LAMBDA * 2.0,
            "seed": SEED,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "runtime_seconds": time.time() - t0,
            "models_run": model_names,
        },
        "items": items,
        "models": models_out,
    }
    with open(out_path, "w") as f:
        json.dump(raw, f, allow_nan=False)
    log(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
