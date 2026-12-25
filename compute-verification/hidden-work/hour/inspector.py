"""The inspector: its own process and clock. Usage: inspector.py <port> <out file>

It sends a fresh random value every 8 to 12 seconds, unannounced, and times one chained fingerprint per logged step. It never
pauses. The operator sends the full log later, and score.py checks it against the fingerprints received here.
"""
import json
import os
import pathlib
import random
import socket
import sys
import threading
import time

from shared import SCALE

server = socket.create_server(("127.0.0.1", int(sys.argv[1])))
c, _ = server.accept()
c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
values, at, hashes = [], [], bytearray()


def values_out():
    while True:
        v = os.urandom(32)
        values.append([time.monotonic(), v.hex()])
        try:
            c.sendall(v)
        except OSError:
            return
        time.sleep(random.SystemRandom().uniform(8, 12) * max(SCALE, 0.2))


threading.Thread(target=values_out, daemon=True).start()
while got := c.recv(4096):
    now = time.monotonic()
    hashes += got
    at += [round(now, 6)] * (len(hashes) // 32 - len(at))
out = pathlib.Path(sys.argv[2])
out.with_suffix(".hashes").write_bytes(hashes)
out.write_text(json.dumps({"values": values, "at": at}))
