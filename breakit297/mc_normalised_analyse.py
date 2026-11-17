import re,sys,collections
f=sys.argv[1]
d=collections.defaultdict(list)
for l in open(f):
    p=[x.strip() for x in l.split("|")]
    if len(p)<5: continue
    m=re.search(r"relerr=([+-][\d.]+)%",l); r=re.search(r"rate=\S+\(([\d.e+-]+)\)",l); z=re.search(r"z=([+-][\d.]+|[+-]?nan)",l)
    if not m: continue
    kind="probe" if p[3].startswith("probe") else "lookup" if p[3].startswith("lookup") else "corr" if p[3].startswith("corr") else "flat"
    d[(p[1],kind)].append((float(m.group(1))/100,float(r.group(1)),(99.0 if (not z or "nan" in z.group(1)) else float(z.group(1))),p[2],p[3]))
print("quantity, kind: n, max|err|/rate, mean relerr, sig(>3SE) pos/neg, worst case")
for k,v in sorted(d.items()):
    w=max(v,key=lambda t:abs(t[0])/t[1])
    print(f"{k[0]:24s} {k[1]:7s} n={len(v):3d} max|e|/rate={abs(w[0])/w[1]:.2f} meanerr={sum(t[0] for t in v)/len(v):+.3%} pos={sum(t[0]>0 and abs(t[2])>3 for t in v)}/neg={sum(t[0]<0 and abs(t[2])>3 for t in v)} worst={w[3]} {w[4]} err={w[0]:+.2%}")
