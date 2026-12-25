import hashlib,json,random,os
from collections import Counter
d=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../results/T4/')
log=json.load(open(d+'log.json')); sec=json.load(open(d+'secret.json'))['codes']
rng=lambda *k: random.Random(hashlib.sha256(repr(k).encode()).digest())
def order(w,c):
    q=[f"c{i}" for i in range(96)]
    if c:
        for j in rng("code",w,c).sample(range(48),24): q[2*j],q[2*j+1]=q[2*j+1],q[2*j]
    return q
tot=pred=0
for w,steps in enumerate(log):
    start,inf={},[]
    for s,(ids,*_) in enumerate(steps):
        for i in ids:
            if i not in start: start[i]=s
            if i[0]=='c' and i not in inf: inf.append(i)
    true=order(w,sec[w])
    wrong=[(a,b) for a,b in zip(true,inf) if a!=b]
    same_step=all(start[a]==start[b] for a,b in wrong)
    # Relative rank of each customer in both queues: a step can match only if no pair present is inverted.
    pt={i:k for k,i in enumerate(true)}; pi={i:k for k,i in enumerate(inf)}
    ok=0
    for ids,*_ in steps:
        c=[i for i in ids if i[0]=='c']
        ok+= sorted(c,key=pt.get)==sorted(c,key=pi.get)
    tot+=len(steps); pred+=ok
    print(w,'steps',len(steps),'misplaced',len(wrong),'all in a shared start step',same_step,'steps with no inverted pair',ok)
print('predicted matches',pred,'of',tot,'observed 2209')
print('example joint step n:',next((list(zip(x[0],x[1]))[:4]+list(zip(x[0],x[1]))[-4:]) for x in log[0] if sum(m>1 for m in x[1])>1 and max(x[1])>1))
