"""Fetch signed GPU reports on the protected machine, one per random value, and time each one.

Usage: collect.py <label> <count> [nonce-hex]. Writes reports/<label>-<i>.bin and .json, and the certificate chain once.
"""
import json
import pathlib
import secrets
import sys
import time

import pynvml as nv

label, count = sys.argv[1], int(sys.argv[2])
given = bytes.fromhex(sys.argv[3]) if len(sys.argv) > 3 else None
if given is not None and (len(given) != 32 or count != 1):
    sys.exit("a given nonce must be 32 bytes, with a count of 1")
out = pathlib.Path("reports")
out.mkdir(exist_ok=True)
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
chain = nv.nvmlDeviceGetConfComputeGpuCertificate(gpu)
(out / "chain.pem").write_bytes(bytes(chain.attestationCertChain[: chain.attestationCertChainSize]))
times = []
for i in range(count):
    nonce = given or secrets.token_bytes(32)
    busy = nv.nvmlDeviceGetUtilizationRates(gpu).gpu
    start = time.perf_counter()
    r = nv.nvmlDeviceGetConfComputeGpuAttestationReport(gpu, nonce)
    ms = (time.perf_counter() - start) * 1000
    times.append(ms)
    (out / f"{label}-{i}.bin").write_bytes(bytes(r.attestationReport[: r.attestationReportSize]))
    (out / f"{label}-{i}.json").write_text(json.dumps({"nonce": nonce.hex(), "ms": ms, "busy_percent": busy}))
times.sort()
print(f"{label}: {count} reports, ms min {times[0]:.1f} median {times[count // 2]:.1f} max {times[-1]:.1f}")
