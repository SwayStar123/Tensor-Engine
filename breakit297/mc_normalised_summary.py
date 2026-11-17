import re,sys
for f in sys.argv[1:]:
    rows=[l.rstrip() for l in open(f)]
    print("=====",f,len(rows))
    fails=[];ref=[]
    for l in rows:
        if l.startswith(("REFUSED","ERROR")): ref.append(l); continue
        m=re.search(r"relerr=([+-][\d.]+)%",l)
        if l.startswith("FAIL") and m and abs(float(m.group(1)))<1e-7: continue  # fp noise on deterministic quantity
        if l.startswith("FAIL"): fails.append(l)
    print("true FAIL:",len(fails),"refused/error:",len(ref),"pass-or-noise:",len(rows)-len(fails)-len(ref))
    for l in fails: print(l[:300])
    seen=set()
    for l in ref:
        k=re.sub(r"\(.*?\)","",l)[:60]
        print(l[:330])
