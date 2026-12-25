import sys,re,base64
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
rep=bytes.fromhex(re.sub(r'[^0-9a-fA-F]','',open(sys.argv[1]).read()))
raw=open(sys.argv[2],'rb').read()
if b'BEGIN' not in raw: raw=base64.b64decode(raw)
certs=x509.load_pem_x509_certificates(raw)
root=x509.load_pem_x509_certificate(open(sys.argv[3],'rb').read())
for i,c in enumerate(certs): print(i,c.subject.rfc4514_string(),'| issuer',c.issuer.rfc4514_string(),'| serial',hex(c.serial_number)[:22],'|',c.not_valid_before_utc.date(),c.not_valid_after_utc.date())
for i in range(len(certs)-1): certs[i].verify_directly_issued_by(certs[i+1])
print('chain ok; root matches pinned:',certs[-1].fingerprint(hashes.SHA256())==root.fingerprint(hashes.SHA256()))
def ok(b):
    s=b[-96:]; sig=encode_dss_signature(int.from_bytes(s[:48],'big'),int.from_bytes(s[48:],'big'))
    try: certs[0].public_key().verify(sig,b[:-96],ec.ECDSA(hashes.SHA384())); return True
    except Exception as e: return False
print('report signature ok:',ok(rep))
for name,off in [('nonce',4),('measurement',200),('driver version',len(rep)-96-400)]:
    x=bytearray(rep); x[off]^=1; print('flip one bit in',name,'->',ok(bytes(x)))
