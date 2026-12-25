"""Build a POI1 proof for any prompt and any reply, using only the public weights. Never runs the model.

Works because poi/verifier.py never ties a layer's claimed input or output to any other layer, to the
lookups, or to the logits, and reads its two violation counts from the proof itself.
"""
import random
import numpy as np
from poi.proof_format import serialize_proof
from poi.transcript import P, INV2, FiatShamirTranscript, build_eq_table_np

LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def bits(n):
    return max(1, (n - 1).bit_length())


def forge(model, prompt, reply, engine, seed=0):
    rng = random.Random(seed)
    rand = lambda: rng.randrange(1, P)
    seq = list(prompt) + list(reply[:-1])
    s, d = bits(len(seq)), bits(model.D)
    top = [rng.randrange(200_000, 500_000) for _ in reply]
    tr = FiatShamirTranscript(b"POI-M61-V1")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"seq_tokens", seq)
    tr.absorb_i32(b"gen_tokens", reply)
    tr.absorb_i32(b"claimed_max_logits", top)

    def sumcheck(tag, m_bits, n_bits, k_bits, weight=None):
        """Random rounds that satisfy every equation; the free value `fu` absorbs the difference."""
        tr.squeeze_vec(tag + b":r_row", m_bits)
        r_col = tr.squeeze_vec(tag + b":r_col", n_bits)
        claim = exp = rand()
        tr.absorb_u64(tag + b":claim", claim)
        polys, r_k = [], []
        for rnd in range(k_bits):
            s0, s2 = rand(), rand()
            s1 = (exp - s0) % P
            polys.append((s0, s1, s2))
            tr.absorb_u64(tag + f":r{rnd}".encode(), polys[-1])
            c = tr.squeeze_m61(tag + f":c{rnd}".encode())
            r_k.append(c)
            c2 = (s2 - 2 * s1 + s0) * INV2 % P
            exp = (s0 + (s1 - s0 - c2) * c + c2 * c * c) % P
        fv = rand()
        if weight is not None:
            n, k = weight.shape
            fv = engine.eval_mle_i8(weight, build_eq_table_np(r_col)[:n], build_eq_table_np(r_k)[:k])
        fu = exp * pow(fv, P - 2, P) % P
        tr.absorb_u64(tag + b":final", (fu, fv))
        return {"claimed_eval": claim, "polys": polys, "fu": fu, "fv": fv}

    def scale_bind(tag, n_bits):
        tr.squeeze_vec(tag + b":sb_r", s)
        tr.squeeze_vec(tag + b":sb_c", n_bits)
        v = rand()
        tr.absorb_u64(tag + b":sb", (v, v, 0))
        return {"lhs": v, "rhs": v, "bad_rem_count": 0}

    eq_s = build_eq_table_np(tr.squeeze_vec(b"emb:s", s))[:len(seq)]
    eq_d = build_eq_table_np(tr.squeeze_vec(b"emb:d", d))[:model.D]
    embed = engine.eval_mle_i32(model.embed_q14[seq], eq_s, eq_d)
    tr.absorb_u64(b"emb:eval", embed)

    layers = []
    for i, ld in enumerate(model.layers):
        t = f"L{i}".encode()
        tr.squeeze_vec(t + b":ws", s)
        tr.squeeze_vec(t + b":wd", d)
        a, b, c = rand(), rand(), rand()
        wire = (a, b, c, (a + b + c) % P)
        tr.absorb_u64(t + b":wire", wire)
        lin, sb = {}, {}
        for p in LINEARS:
            n, k = ld[f"{p}_w"].shape
            tag = t + b":" + p.encode()
            lin[p] = sumcheck(tag, s, bits(n), bits(k), ld[f"{p}_w"])
            sb[p] = scale_bind(tag, bits(n))
        qk = sumcheck(t + b":attn_qk", s, s, d)
        tr.squeeze_m61(t + b":h_sel")
        hi = sumcheck(t + b":pv_hi", s, bits(model.hd), s)
        lo = sumcheck(t + b":pv_lo", s, bits(model.hd), s)
        layers.append(dict(zip(("res_in_eval", "o_eval", "down_eval", "res_out_eval"), wire),
                           linears=lin, scale_binds=sb, attn_qk=qk, attn_pv_hi=hi, attn_pv_lo=lo))

    v_bits = bits(model.vocab_size)
    head = sumcheck(b"lm_head", s, v_bits, d, model.lm_head_w)
    head_sb = scale_bind(b"lm_head", v_bits)
    logups = {}
    n_seq, n_l = len(seq), model.n_layers
    sizes = {"inv_rms": n_seq * (2 * n_l + 1), "silu": n_seq * model.D_ffn * n_l, "exp": model.H * n_seq**2 * n_l}
    for key, table in (("inv_rms", "inv_rms_q14"), ("silu", "silu_q9"), ("exp", "exp_q14")):
        tag = f"lu:{key}".encode()
        idx = np.sort(np.random.default_rng(seed).choice(np.arange(16384, 49152), 500, replace=False)).astype(np.uint16)
        cnt = np.full(500, sizes[key] // 500, np.uint32)
        cnt[0] += sizes[key] % 500
        tr.absorb_bytes(tag + b":h_idx", idx.tobytes())
        tr.absorb_bytes(tag + b":h_cnt", cnt.tobytes())
        al, be = tr.squeeze_m61(tag + b":alpha"), tr.squeeze_m61(tag + b":beta")
        val = engine.eval_logup_rhs_from_sparse(idx, cnt, model.luts[table], al, be)
        tr.absorb_u64(tag + b":res", (val, val))
        logups[key] = {"lhs": val, "rhs": val, "nz_idx": idx, "nz_cnt": cnt}

    eq_g = build_eq_table_np(tr.squeeze_vec(b"am:g", bits(len(reply))))[:len(reply)]
    eq_v = build_eq_table_np(tr.squeeze_vec(b"am:v", v_bits))[:model.vocab_size]
    max_eval = sum(int(x) for x in eq_v) * sum(int(e) * t for e, t in zip(eq_g, top)) % P
    logits_eval = rand()
    return serialize_proof({
        "model_id": model.model_id, "model_digest": model.model_digest, "n_layers": model.n_layers,
        "prompt_len": len(prompt), "seq_tokens": seq, "gen_tokens": list(reply), "claimed_max_logits": top,
        "embed_eval": embed, "layers": layers, "lm_head_sc": head, "lm_head_sb": head_sb, "global_logups": logups,
        "argmax_proof": {"logits_eval": logits_eval, "max_eval": max_eval,
                         "gap_eval": (max_eval - logits_eval) % P, "neg_cnt": 0}})
