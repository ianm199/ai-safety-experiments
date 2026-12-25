"""The operator's request log. It is committed as a Merkle root before the auditor picks entries."""
import dataclasses
import hashlib
import json
import secrets


def _h(tag, *parts):
    return hashlib.sha256(tag + b"".join(parts)).digest()


@dataclasses.dataclass(frozen=True, slots=True)
class Entry:
    """One request as the client sent it, and the reply it got. `seed` is chosen by the client."""

    request_id: str
    model: str
    prompt: tuple
    reply: tuple
    max_tokens: int
    temperature_q8: int = 0
    seed: str = ""

    def leaf(self, index, salt):
        return _h(b"\0", json.dumps([index, dataclasses.astuple(self)]).encode(), salt)


@dataclasses.dataclass(frozen=True, slots=True)
class Commitment:
    root: bytes
    count: int


class Log:
    def __init__(self, entries):
        self.entries = list(entries)
        self.salts = [secrets.token_bytes(16) for _ in self.entries]
        self.levels = [[e.leaf(i, s) for i, (e, s) in enumerate(zip(self.entries, self.salts))]]
        while len(self.levels[-1]) > 1:
            row = self.levels[-1]
            row = row + [_h(b"\2")] * (len(row) % 2)
            self.levels[-1] = row
            self.levels.append([_h(b"\1", row[i], row[i + 1]) for i in range(0, len(row), 2)])

    def commit(self):
        return Commitment(self.levels[-1][0], len(self.entries))

    def open(self, i):
        path, j = [], i
        for row in self.levels[:-1]:
            path.append(row[j ^ 1])
            j //= 2
        return self.entries[i], self.salts[i], path


def in_log(commitment, i, entry, salt, path):
    depth = max(commitment.count - 1, 0).bit_length()
    if not 0 <= i < commitment.count or len(path) != depth:
        return False
    node = entry.leaf(i, salt)
    for sibling in path:
        node = _h(b"\1", sibling, node) if i & 1 else _h(b"\1", node, sibling)
        i //= 2
    return node == commitment.root
