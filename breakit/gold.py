import re, random, collections
def parse(path):
    rows, header, ctx = {}, None, []
    for line in open(path):
        line=line.rstrip("\n")
        if line.startswith("==="): ctx=[line]; header=None; continue
        if line.startswith("--- "): header = (ctx[0] if ctx else "") + " || " + line; continue
        if header and line and not line.startswith(("param","-----","  ")):
            name=line.split()[0]
            k=(header,name); n=0
            while k in rows: n+=1; k=(header,name+f"#{n}")
            rows[k]=line
    return rows
o,n=parse("breakit/old.txt"),parse("breakit/new.txt")
changed=[k for k in n if k in o and o[k].split()!=n[k].split()]
print("rows",len(n),"changed",len(changed), "only-old", len(set(o)-set(n)), "only-new", len(set(n)-set(o)))
cat=collections.Counter()
def kind(old,new):
    a = "underived" if "are underived" in old else "violate" if "violate" in old else "other-undet" if "undetermined" in old else "derived"
    b = "couples" if "couples entries" in new else "notmono" if "not monotone" in new else "undet-other" if "undetermined" in new else "derived"
    return a+"->"+b
for k in changed: cat[kind(o[k],n[k])]+=1
for c,v in cat.most_common(): print(v,c)
import sys
if len(sys.argv)>1:
    random.seed(int(sys.argv[1]))
    for k in random.sample(changed, int(sys.argv[2])):
        print("\n##", k[0][:60], "...", k[0][k[0].find("TrainingScale"):][:400] if "TrainingScale" in k[0] else k[0][-80:])
        print("OLD", re.sub(r"\s+"," ",o[k])[:250]); print("NEW", re.sub(r"\s+"," ",n[k])[:250])

if len(sys.argv)>3:
    import collections
    agg=collections.Counter()
    for k in changed:
        sec=k[0].split("||")[0].strip(); opt=sec.split("/")[1].strip() if "/" in sec else sec
        ts=re.search(r"axis_ranges=(.*?), regime.*stationary_response=(\S+?),.*mean_noise_ratio=(\S+?),", k[0])
        new=re.sub(r"\s+"," ",n[k]).split(" ")
        parts=re.split(r"\s{2,}", n[k]); lr=(parts[4] if len(parts)>4 else n[k])[:40]
        agg[(opt, ts.group(1)[:40] if ts else None, ts.group(2) if ts else None, ts.group(3) if ts else None, kind(o[k],n[k]), lr if "undet" not in lr else "UNDET")]+=1
    for k,v in sorted(agg.items(), key=lambda x:-x[1])[:60]: print(v,k)
if len(sys.argv)>4:
    c=collections.Counter(re.search(r"transform (\S+?):", n[k]).group(1) for k in changed if "couples entries" in n[k])
    print(c)
    one=[k for k in changed if kind(o[k],n[k])=="underived->undet-other"][0]; print(one[0][:80]); print(re.sub(r"\s+"," ",o[one])[:400]); print(re.sub(r"\s+"," ",n[one])[:600])
