"""The inspector: its own process and its own clock. Usage: inspector.py <port> <steps per window> <out file>

For each window it sends a value and waits for one fingerprint per GPU step. It times each arrival. It is not told what the
operator is doing in that window.
"""
import hashlib
import json
import pathlib
import socket
import sys
import time

port, steps, out = int(sys.argv[1]), int(sys.argv[2]), pathlib.Path(sys.argv[3])
server = socket.create_server(("127.0.0.1", port))
c, _ = server.accept()
c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
windows = []
while c.recv(1) == b"R":  # The operator is ready.
    value = hashlib.sha256(f"clock {len(windows) % 3}".encode()).digest()  # Three values in turn, so evidence can be compared between windows.
    t0, at, buf = time.monotonic(), [], b""
    c.sendall(value)
    while len(at) < steps:
        got = c.recv(4096)
        now = time.monotonic()
        if not got:
            sys.exit("operator left")
        buf += got
        while len(at) < len(buf) // 32:
            at.append(round(now - t0, 5))
    windows.append({"value": len(windows) % 3, "seconds": at[-1], "at": at, "last": buf[-32:].hex()})
    part = out.with_suffix(".part")
    part.write_text(json.dumps(windows))
    part.rename(out)  # The operator script reads this file between windows.
