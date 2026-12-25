"""A recorder for ordinary vLLM 0.35, plus the switch the attacks use to slip work past it.

For every GPU step it logs who was in the batch, how many tokens each had, the padded size and the times, together with a
SHA-256 of the model's final output for every token and for the padding. Each step's record is chained to the one before.
The output is copied off the GPU in the background, so the compiled graphs and async scheduling stay on.
"""
import hashlib
import json
import queue
import threading
import time

import torch
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

name_of = lambda req_id: req_id.split("-")[0]


class Recorder:
    def __init__(self):
        self.on, self.pick, self.filler, self.steps, self.work = False, None, None, [], queue.Queue()
        self.per_token, self.steer, self.sink = True, {}, None
        threading.Thread(target=self._hash, daemon=True).start()

    def begin(self, on=True):
        self.steps, self.on = [], on

    def end(self):
        self.work.join()
        self.on = False
        steps, self.steps = self.steps, []
        return steps

    def _hash(self):
        while True:
            rec, rows, start, mid, stop, n = self.work.get()
            stop.synchronize()
            data, width = memoryview(rows.numpy()).cast("B"), rows.shape[1] * 2
            rec["gpu_ms"], rec["forward_ms"] = start.elapsed_time(stop), start.elapsed_time(mid)
            if not self.per_token:  # One hash for the whole step.
                rec["rows"], rec["pad"], rec["pad_ok"] = hashlib.sha256(data).hexdigest()[:16], None, None
                self.work.task_done()
                continue
            rec["rows"] = [hashlib.sha256(data[k * width:(k + 1) * width]).hexdigest()[:16] for k in range(n)]
            rec["pad"] = hashlib.sha256(data[n * width:]).hexdigest()[:16] if len(data) > n * width else None
            rec["pad_ok"] = bool(torch.isfinite(rows[n:]).all()) if len(data) > n * width else None
            if self.sink:
                self.sink(rec)
            self.work.task_done()


rec = Recorder()


def chain(steps):
    """The value an operator would hand over after each step."""
    h, out = "", []
    for s in steps:
        h = hashlib.sha256((h + json.dumps([s["ids"], s["n"], s["size"], s["rows"], s["pad"]])).encode()).hexdigest()
        out.append(h)
    return out


def install():
    prepare, sampler, execute, sample, schedule = GPUModelRunner.prepare_inputs, GPUModelRunner.sample, GPUModelRunner.execute_model, GPUModelRunner.sample_tokens, AsyncScheduler.schedule

    def prepare_inputs(self, *a, **k):
        b = prepare(self, *a, **k)
        n, m = b.num_tokens, b.num_tokens_after_padding
        if rec.on and m > n:  # Leftover tokens from earlier steps would make the padding depend on the neighbours.
            b.input_ids[n:m] = rec.filler[:m - n]
            b.positions[n:m] = 0
        return b

    def execute_model(self, so, *a, **k):
        if rec.on:
            self._t = time.perf_counter()
            self._start = torch.cuda.Event(enable_timing=True)
            self._start.record()
        return execute(self, so, *a, **k)

    def sample_tokens(self, *a, **k):
        st = self.execute_model_state
        if not rec.on or st is None:
            return sample(self, *a, **k)
        b, hs = st.input_batch, st.hidden_states
        rows = torch.empty(hs.shape, dtype=hs.dtype, pin_memory=True)
        rows.copy_(hs, non_blocking=True)
        mid = torch.cuda.Event(enable_timing=True)
        mid.record()
        out = sample(self, *a, **k)
        stop = torch.cuda.Event(enable_timing=True)
        stop.record()
        r = {"ids": [name_of(i) for i in b.req_ids], "n": [int(x) for x in b.num_scheduled_tokens], "size": int(hs.shape[0]),
             "full": bool(b.num_reqs_after_padding != b.num_reqs or hs.shape[0] == b.num_reqs), "t": self._t}
        rec.steps.append(r)
        rec.work.put((r, rows, self._start, mid, stop, b.num_tokens))
        return out

    def draw(self, hidden_states, b, *a, **k):
        out = sampler(self, hidden_states, b, *a, **k)
        for row, i in enumerate(b.req_ids if rec.steer else ()):  # The steering attack: swap one drawn token.
            at, token = rec.steer.get(name_of(i), (None, None))
            if at is not None and int(b.num_computed_tokens_np[row]) + int(b.num_scheduled_tokens[row]) == at:
                out[0].sampled_token_ids[row] = token
        return out

    def scheduled(self, *a, **k):
        if rec.pick is None:
            return schedule(self, *a, **k)
        allowed, held = rec.pick(list(self.running), len(self.waiting))
        self.running = allowed
        try:
            return schedule(self, *a, **k)
        finally:
            self.running = self.running + held

    GPUModelRunner.prepare_inputs, GPUModelRunner.sample, GPUModelRunner.execute_model, GPUModelRunner.sample_tokens = prepare_inputs, draw, execute_model, sample_tokens
    AsyncScheduler.schedule = scheduled
