import sys,struct,hashlib,re,json
d=open(sys.argv[1]).read().strip()
b=bytes.fromhex(re.sub(r'[^0-9a-fA-F]','',d))
req,res=b[:37],b[37:]
print("total bytes",len(b),"spdm",hex(req[0]),"code",hex(req[1]),"nonce",req[4:36].hex())
n=res[4]; mlen=int.from_bytes(res[5:8],'little'); print("blocks",n,"record bytes",mlen)
i=8;m={}
while i<8+mlen:
    idx=res[i];sz=int.from_bytes(res[i+2:i+4],'little');v=res[i+4:i+4+sz];m[idx]=(v[0],v[3:]);i+=4+sz
z=[k for k,(t,v) in m.items() if not any(v)]
print("zero-valued",len(z),"lens",{len(v) for _,v in m.values()},"types",{t for t,_ in m.values()})
print("responder nonce",res[i:i+32].hex());i+=32
ol=int.from_bytes(res[i:i+2],'little');i+=2;o=res[i:i+ol];i+=ol
N={1:'cert issuer',2:'authority key id',3:'driver version',4:'gpu info',5:'sku',6:'vbios version',7:'manufacturer',8:'tamper detection',9:'smc',10:'vpr',11:'nvdec0 status',12:'msr count',13:'cpr info',14:'board id',15:'chip sku',16:'chip sku mod',17:'project',18:'project sku',19:'project sku mod',20:'firmware id',21:'protected pcie status',22:'switch pdi',255:'invalid'}
j=0
while j<len(o):
    t,s=struct.unpack('<HH',o[j:j+4]);v=o[j+4:j+4+s];j+=4+s
    print(f"  {t:3} {N.get(t,'?'):22} {s:4}  {v.hex()[:48]}  {''.join(chr(c) if 32<=c<127 else '.' for c in v)[:24]}")
print("signature bytes",len(res)-i)
