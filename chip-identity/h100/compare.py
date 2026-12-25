"""Check every report's signature and nonce, then list the fields that differ between labels.

Usage: compare.py <reports-dir> <root.pem>. Labels come from collect.py. Exits 1 if any report fails a check.
"""
import json
import pathlib
import struct
import sys

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature


def fields(b):
    res, out = b[37:], {"requester nonce": b[4:36]}
    i, end = 8, 8 + int.from_bytes(res[5:8], "little")
    while i < end:
        size = int.from_bytes(res[i + 2:i + 4], "little")
        out[f"measurement {res[i]}"] = res[i + 4:i + 4 + size]
        i += 4 + size
    out["chip nonce"] = res[i:i + 32]
    i += 32
    size = int.from_bytes(res[i:i + 2], "little")
    o, i = res[i + 2:i + 2 + size], i + 2 + size
    j = 0
    while j < len(o):
        t, s = struct.unpack("<HH", o[j:j + 4])
        out[f"field {t}"] = o[j + 4:j + 4 + s]
        j += 4 + s
    out["signature"] = res[i:]
    return out


def signed(b, key):
    s = b[-96:]
    try:
        key.verify(encode_dss_signature(int.from_bytes(s[:48], "big"), int.from_bytes(s[48:], "big")), b[:-96], ec.ECDSA(hashes.SHA384()))
        return True
    except InvalidSignature:
        return False


folder = pathlib.Path(sys.argv[1])
certs = x509.load_pem_x509_certificates((folder / "chain.pem").read_bytes())
root = x509.load_pem_x509_certificate(pathlib.Path(sys.argv[2]).read_bytes())
for a, b in zip(certs, certs[1:]):
    a.verify_directly_issued_by(b)
if certs[-1].fingerprint(hashes.SHA256()) != root.fingerprint(hashes.SHA256()):
    sys.exit("the chain does not end at NVIDIA's root")
groups, bad = {}, []
for p in sorted(folder.glob("*.bin")):
    b = p.read_bytes()
    f = fields(b)
    if not signed(b, certs[0].public_key()):
        bad.append(f"{p.name}: signature")
    if f["requester nonce"].hex() != json.loads(p.with_suffix(".json").read_text())["nonce"]:
        bad.append(f"{p.name}: nonce")
    groups.setdefault(p.stem.rsplit("-", 1)[0], []).append(f)
if not groups:
    sys.exit("no reports found")
names = sorted({n for g in groups.values() for f in g for n in f})
seen = {n: {label: {f.get(n) for f in g} for label, g in groups.items()} for n in names}
print("reports:", {k: len(g) for k, g in groups.items()}, "| failed checks:", bad or "none")
print("varies within a label:", [n for n in names if any(len(v) > 1 for v in seen[n].values())])
print("steady within labels, differs between them:", [n for n in names if all(len(v) == 1 for v in seen[n].values()) and len(set.union(*seen[n].values())) > 1])
sys.exit(bool(bad))
