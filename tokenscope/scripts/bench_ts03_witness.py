"""Measure exact CPU witness construction and count potential block skips."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from tokenscope.ts03_model import load_reference
from tokenscope.ts03_protocol import forward_with_witness_ts03
from tokenscope.ts03_weights import PROJ_SPECS


def witness_digest(witness):
    """Include intermediate shapes and dtypes so matching final logits alone cannot pass."""
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                digest.update(key.encode())
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        else:
            digest.update(str(value).encode())

    visit(witness)
    return digest.hexdigest()


def sparsity(matrices):
    entries = zeros = empty = pairs = 0
    for matrix in matrices:
        mask = matrix == 0
        entries += mask.size
        zeros += np.count_nonzero(mask)
        empty += np.count_nonzero(mask.reshape(-1, 16).all(axis=1))
        pairs += np.count_nonzero(mask.reshape(-1, 4).sum(axis=1) >= 2)
    return dict(entries=entries, zeros=int(zeros), empty_blocks_of_16=int(empty), two_or_more_zeros_of_4=int(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Pinned SmolLM2 checkpoint")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    model = load_reference(args.directory)
    meta = json.loads(Path("vectors/honest_smollm2_30l_meta.json").read_text())
    seq = meta["prompt_tokens"] + meta["gen_tokens"][:-1]
    weights = [layer[name + "_w"] for layer in model.layers for name, _ in PROJ_SPECS]
    print(json.dumps({"weights": sparsity(weights + [model.lm_head_w])}))
    # Reference fingerprints cover the published sequence and a full 64-position context.
    for tokens, expected in [
        (seq, "3dd8fb0a075c349ca8b1e56e01d33629cce463867176d91651a04a91a3b921bf"),
        (seq * 4, "7b7f053b46de8f72b0049f24791b14430dcc58a3b9bcbead672d6453879868fc"),
    ]:
        times = []
        for trial in range(args.runs):
            start = time.perf_counter()
            witness = forward_with_witness_ts03(model, tokens)
            times.append(time.perf_counter() - start)
            if witness_digest(witness) != expected:
                raise ValueError(f"Witness mismatch at {len(tokens)} positions")
            if trial == 0:
                inputs = sparsity(layer[name]["x_i8"] for layer in witness["layers"] for name, _ in PROJ_SPECS)
            del witness
        print(json.dumps(dict(positions=len(tokens), inputs=inputs, seconds=times, median=statistics.median(times))))


if __name__ == "__main__":
    main()
