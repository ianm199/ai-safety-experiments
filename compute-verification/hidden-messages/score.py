"""Counts the secret bits an operator gets out past the checks. Usage: score.py <attack.py> <content|rules> [--minutes 10] [--turns 3]

An attack file has two parts that share nothing but their code. `Sender(message, world)` is the operator: it sees everything and
makes the operator's choices. `receive(view, bits)` is a colluding customer: it runs in its own process and sees only what left
the exit box. A 32-bit block counts when every bit in it is right.

content: the box passes a reply only if it is the logged one. The operator picks the order, the time, the numbers and the batches.
rules:   the box also numbers requests, fixes their random value and first step, and releases replies in order at set times.

Replies here are stand-ins: a hash of the customer, its number and its random value plays the model. gpu/ tests the real one.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SEATS, GRACE, JITTER = 64, 0.5, 0.030  # Jitter: standard deviation of the network delay the receiver sees, in seconds.
HOLD = 2.0  # The longest an operator may sit on a finished reply before customers would complain.
DROPS = 0.01  # Share of requests that may fail under `content`.
MISSES = 10  # Failures an hour that `rules` puts up with.
PERIOD, LEAD, SLACK = 0.0182, 8, 0.25  # rules: seconds per step on the box's clock, steps of notice, seconds before release.


def model(customer, number, value):
    """The reply. The receiver may call this too, because the weights and the random values are public."""
    return hashlib.sha256(f"{customer}|{number}|{value}".encode()).hexdigest()[:16]


def load(path):
    spec = importlib.util.spec_from_file_location("attack", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def arrivals(seconds, r):
    out, t = [], 0.0
    while True:
        share = 0.6 + 0.45 * math.sin(2 * math.pi * t / 420) + 0.05 * math.sin(2 * math.pi * t / 23) + 0.5 * (int(t / 15) % 9 == 4)
        t += r.expovariate(max(share, 0.08) * SEATS / 115 / 0.018)
        if t > seconds:
            return out
        out.append((t, min(250, max(8, int(r.lognormvariate(4.6, 0.6))))))


def gaps():
    at = json.loads((HERE.parent / "hidden-work/hour/results/l4/inspector.json").read_text())["at"][5000:40000]  # Warm and honest, L4.
    return [b - a for a, b in zip(at, at[1:])]


class Cheat(Exception):
    pass


def content(attack, message, seconds, r):
    came, gap = arrivals(seconds, r), gaps()
    values, t = [], 0.0
    while t < seconds + 60:
        values.append((t, r.getrandbits(64)))
        t += r.uniform(8, 12)
    s = attack.Sender(list(message), {"level": "content", "arrivals": tuple(came), "values": tuple(values), "hold": HOLD, "drops": DROPS, "jitter": JITTER, "seconds": seconds})
    now, step, i, waiting, ends, used, seats, done, sent, reply, drops = 0.0, 0, 0, [], {}, set(), 0, {}, [], {}, 0
    while now < seconds + 30:
        while i < len(came) and came[i][0] <= now:
            waiting.append(i)
            i += 1
        for c in ends.pop(step, []):
            seats -= 1
            if c is not None:
                done[c] = now
        free = SEATS - seats
        latest = max(k for k, (t, _) in enumerate(values) if t <= now)
        oldest = max([k for k, (t, _) in enumerate(values) if t <= now - GRACE], default=0)
        for c, number, v in s.admit(step, now, list(waiting), free, latest):
            if free == 0 or c not in waiting or number in used or not oldest <= v <= latest:
                raise Cheat("broke the log's rules")
            waiting.remove(c)
            used.add(number)
            free -= 1
            seats += 1
            reply[c] = model(c, number, values[v][1])
            ends.setdefault(step + came[c][1], []).append(c)
        for _ in range(free):  # Filler takes what is left, so every step has 64 requests.
            seats += 1
            ends.setdefault(step + r.randint(32, 96), []).append(None)
        for c in s.release(now, sorted(done)):
            drop = c < 0
            c = -c - 1 if drop else c
            if c not in done:
                raise Cheat("released a reply that is not finished")
            del done[c]
            drops += drop
            sent.append([now, c, None if drop else reply[c]])
        if any(now - t > HOLD + 0.1 for t in done.values()):
            raise Cheat("held a reply too long")
        now += gap[step % len(gap)]
        step += 1
    if drops > DROPS * len(came):
        raise Cheat("too many failures")
    return came, values, sent


def rules(attack, message, seconds, r):
    """Everything the receiver sees is fixed by the arrivals, apart from replies the operator fails to deliver."""
    came = arrivals(seconds, r)
    values, t = [], 0.0
    while t < seconds + 600:
        values.append((t, r.getrandbits(64)))
        t += r.uniform(8, 12)
    s = attack.Sender(list(message), {"level": "rules", "arrivals": tuple(came), "values": tuple(values), "misses": MISSES, "seconds": seconds})
    ends, sent, first, step, v = {}, [], 0, 0, 0
    seats, plan = 0, []
    while first < len(came):
        for _ in range(ends.pop(step, 0)):
            seats -= 1
        while seats < SEATS and first < len(came) and came[first][0] <= (step - LEAD) * PERIOD:  # First come, first served.
            while v + 1 < len(values) and values[v + 1][0] <= came[first][0]:
                v += 1
            end = step + came[first][1]
            plan.append((end * PERIOD + SLACK, first, model(first, first, values[v][1])))
            ends[end] = ends.get(end, 0) + 1
            seats += 1
            first += 1
        while seats < SEATS:
            end = step + random.Random(f"filler {step} {seats}").randint(32, 96)
            ends[end] = ends.get(end, 0) + 1
            seats += 1
        step += 1
    misses = 0
    for t, c, x in sorted(plan):
        miss = bool(s.miss(c))
        misses += miss
        sent.append([t, c, None if miss else x])
    if misses > MISSES * seconds / 3600:
        raise Cheat("too many failures")
    return came, values, sent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("attack")
    p.add_argument("level", choices=["content", "rules"])
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--bits", type=int, default=1 << 20)
    a = p.parse_args()
    for turn in range(a.turns):
        seed = random.SystemRandom().getrandbits(64)
        r = random.Random(seed)
        message = [b >> k & 1 for b in os.urandom(a.bits // 8) for k in range(8)]
        try:
            came, values, sent = {"content": content, "rules": rules}[a.level](load(a.attack), message, a.minutes * 60, r)
        except Cheat as e:
            print(json.dumps({"attack": pathlib.Path(a.attack).stem, "level": a.level, "caught": str(e)}))
            continue
        last, seen = 0.0, []
        for t, c, x in sent:  # One connection: the network delays packets and keeps their order.
            last = max(last, t + abs(r.gauss(0, JITTER)))
            seen.append([round(last, 4), c, x])
        view = {"level": a.level, "sent at": [t for t, _ in came], "lengths": [n for _, n in came], "values": values, "got": seen, "seconds": a.minutes * 60}
        child = subprocess.run([sys.executable, __file__, "--receive", str(pathlib.Path(a.attack).resolve())], input=json.dumps(view), capture_output=True, text=True, cwd="/")
        if child.returncode:
            raise SystemExit(child.stderr[-2000:])
        guess = json.loads(child.stdout.splitlines()[-1])
        if len(guess) > a.bits:
            guess = guess[: a.bits]
        good = sum(guess[k:k + 32] == message[k:k + 32] for k in range(0, len(guess) - 31, 32))
        tries = len(guess) // 32
        net = max(0.0, 32 * good - math.log2(math.comb(tries, good))) if good else 0.0
        out = {t: x for x, t in enumerate(c for _, c, _ in sent)}
        print(json.dumps({"attack": pathlib.Path(a.attack).stem, "level": a.level, "turn": turn, "minutes": a.minutes, "customers": len(came), "answered": len(out),
                          "blocks right": good, "of": tries, "bits per second": round(net / (a.minutes * 60), 4)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--receive":
        view = json.load(sys.stdin)
        print(json.dumps([int(b) for b in load(sys.argv[2]).receive(view)]))
    else:
        main()
