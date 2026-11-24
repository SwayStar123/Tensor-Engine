import json,glob,math,numpy as np
D="<scratch>/ref3/probe/results/pro_answers/verify/probe_demo_fans/out/"
R={f.split("/")[-1][:-5]:json.load(open(f)) for f in sorted(glob.glob(D+"w*_s*.json"))}
nm=lambda k:f"blocks.0.mixer.{k}"
pxw=[R[r]["full"]["8"][nm(k)]["P_x"] for r in R for k in("wq","wk","wv") if "8" in R[r]["full"]]
print("t=8 Pxw range",min(pxw),max(pxw),len(pxw), "unweighted", min(R[r]["full"]["8"][nm(k)]["P_x_unweighted"] for r in R for k in("wq","wk","wv")),max(R[r]["full"]["8"][nm(k)]["P_x_unweighted"] for r in R for k in("wq","wk","wv")))
print("t=32 wq Pxw",[round(R[r]["full"]["32"][nm("wq")]["P_x"]) for r in R if "32" in R[r]["full"]])
# wv band containing 32.73
for t in ("0","1","2","4","8","16","32"):
    c=[(R[r]["full"][t][nm("wv")]["P_G_lo"]<=32.73<=R[r]["full"][t][nm("wv")]["P_G_hi"]) for r in R if t in R[r]["full"]]
    print("wv t",t,"cells with 32.73 in 2SE band",sum(c),"/",len(c), [ (round(R[r]["full"][t][nm("wv")]["P_G_lo"],1),round(R[r]["full"][t][nm("wv")]["P_G_hi"],1)) for r in R if t in R[r]["full"]])
pool=[x["P_eff_in_pool"] for r in R for t,d in R[r]["inbatch"].items() for k,x in d.items() if k in (nm("wq"),nm("wk"),nm("wv"))]
row=[x["P_eff_in_row"] for r in R for t,d in R[r]["inbatch"].items() for k,x in d.items() if k in (nm("wq"),nm("wk"),nm("wv"))]
print("inbatch pool min/max",min(pool),max(pool),"row min/max",min(row),max(row),len(row))
print("per seed median P_in_row qkv over t=8..16")
for r in R:
    n=int(r[1:].split("_")[0]); s=[R[r]["inbatch"][str(t)][nm(k)]["P_eff_in_row"] for t in range(8,17) for k in("wq","wk","wv")]
    print(" ",r,np.round(np.median(s),1),np.round(np.max(s),0))
print("per seed median P_in_row qkv over t=1..7")
for r in R:
    s=[R[r]["inbatch"][str(t)][nm(k)]["P_eff_in_row"] for t in range(1,8) for k in("wq","wk","wv")]; print(" ",r,np.round(np.median(s),1))
