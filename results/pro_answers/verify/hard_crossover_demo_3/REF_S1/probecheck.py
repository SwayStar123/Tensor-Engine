import json,glob,math,numpy as np
D="<scratch>/ref3/probe/results/pro_answers/verify/probe_demo_fans/out/"
rows=[]
inb=[]
for f in sorted(glob.glob(D+"w*_s*.json")):
    r=json.load(open(f)); tag=f.split("/")[-1][:-5]; n=int(tag[1:].split("_")[0])
    for t,d in r["full"].items():
        for k in ("wq","wk","wv","w1","w3"):
            x=d[f"blocks.0.{'mlp' if k in ('w1','w3') else 'mixer'}.{k}"]
            rows.append(dict(run=tag,n=n,t=int(t),k=k,**{a:x[a] for a in ("rho2","rho2_se","P_G","P_G_lo","P_G_hi","P_x","P_x_unweighted","P_eff_in_pool","P_eff_in_row","eig_top1")}))
    for t,d in r["inbatch"].items():
        for k in ("wq","wk","wv"):
            x=d[f"blocks.0.mixer.{k}"]; inb.append((tag,n,int(t),k,x["P_eff_in_row"],x["P_eff_in_pool"]))
print("cells total",len(rows))
def law(r): return (1+r["rho2"])/(r["rho2"]/r["P_G"]+1/r["P_x"])
ok=[r for r in rows if r["rho2"]>0 and math.isfinite(r["P_G"]) and r["P_G"]>0 and math.isfinite(r["P_x"])]
e=np.array([math.log2(r["P_eff_in_pool"]/law(r)) for r in ok])
print("law cells",len(ok),"mean %.3f sd %.3f"%(e.mean(),e.std()))
for sel,name in ((lambda r:r["k"] in("wq","wk","wv"),"qkv"),(lambda r:r["rho2"]>=10,"rho>=10"),(lambda r:r["rho2"]<10,"rho<10"),(lambda r:r["t"]>=8,"t>=8")):
    ee=np.array([math.log2(r["P_eff_in_pool"]/law(r)) for r in ok if sel(r)]); print(" ",name,len(ee),"mean %.3f sd %.3f max|e| %.2f"%(ee.mean(),ee.std(),abs(ee).max()))
# null comparison: how good is "signal-only" P_G or noise-only P_x alone?
for name,f in (("P_G only",lambda r:r["P_G"]),("P_x only",lambda r:r["P_x"])):
    ee=np.array([math.log2(r["P_eff_in_pool"]/f(r)) for r in ok]); print(" null",name,"mean %.3f sd %.3f"%(ee.mean(),ee.std()))
# sample of 30 qkv cells listing
rng=np.random.default_rng(0); qkv=[r for r in ok if r["k"] in("wq","wk","wv")]
print("qkv cells",len(qkv))
for i in sorted(rng.choice(len(qkv),30,replace=False)):
    r=qkv[i]; print(f"{r['run']:9s} t={r['t']:2d} {r['k']} rho2 {r['rho2']:8.2f}±{r['rho2_se']:.2f} PG {r['P_G']:7.1f} Pxw {r['P_x']:7.0f} Pxu {r['P_x_unweighted']:5.0f} law {law(r):7.1f} meas {r['P_eff_in_pool']:7.1f} log2 {math.log2(r['P_eff_in_pool']/law(r)):+.3f}")
# (i) wv P_G medians by t
print("\nP_G medians [min,max] per read/t")
for k in ("wv","wq","wk","w1"):
    for t in (0,1,2,4,8,16,32):
        s=[r["P_G"] for r in rows if r["k"]==k and r["t"]==t]
        if s: print(f" {k} t={t:2d} n={len(s)} med {np.median(s):.1f} [{min(s):.1f},{max(s):.1f}]  PGband-hi med {np.median([r['P_G_hi'] for r in rows if r['k']==k and r['t']==t]):.1f}")
# (iii) excursions: in-batch per update for qkv, top cells
print("\nexcursions: rows with h_in(row) >= 500 ; and cells with rho2<=1")
for r in rows:
    if r["k"] in ("wq","wk","wv") and (r["rho2"]<=1.5 or r["P_eff_in_row"]>300):
        print(f" {r['run']} t={r['t']} {r['k']} rho2 {r['rho2']:.2f}±{r['rho2_se']:.2f} PG {r['P_G']:.1f} Pxw {r['P_x']:.0f} Pin_row {r['P_eff_in_row']:.0f} h_in {math.pi/2*r['P_eff_in_row']-1:.0f}")
# (iv) width: P_G medians by width at t=1,8,16 qkv; also P_in(row) all updates
print("\nwidth")
for t in (1,8,16):
    for n in (256,512,1024):
        s=[r for r in rows if r["k"] in("wq","wk","wv") and r["t"]==t and r["n"]==n]
        print(f" t={t:2d} n={n:4d} PG med {np.median([r['P_G'] for r in s]):.1f} Pxw med {np.median([r['P_x'] for r in s]):.0f} Pin_row med {np.median([r['P_eff_in_row'] for r in s]):.0f} max {max(r['P_eff_in_row'] for r in s):.0f}")
print("\nin-batch every update, qkv, by width: P_in_row quantiles over updates 8..16 and h, ratio")
for n in (256,512,1024):
    s=np.array([x[4] for x in inb if x[1]==n and 8<=x[2]<=16])
    q=np.quantile(s,[0,.5,.9,1]); h=np.pi/2*q-1
    print(f" n={n} N={len(s)} P q0/50/90/100 {np.round(q,1)} ratio sqrt(1+h/n) {np.round(np.sqrt(1+h/n),3)}")
s=np.array([x[4] for x in inb if x[1]==256 and 17<=x[2]<=32]); q=np.quantile(s,[0,.5,.9,1]); print(" n=256 t17-32",np.round(q,1),np.round(np.sqrt(1+(np.pi/2*q-1)/256),3))
allm=min(x[4] for x in inb); allM=max(x[4] for x in inb); print("min/max P_in_row all",allm,allM, "count",len(inb))
for P_ in (40,100,200,300,600,1000,1700):
    h=np.pi/2*P_-1; print(f" P {P_}: h {h:.0f} ratio at 256/512/1024/2048:",[round(math.sqrt(1+h/n),3) for n in (256,512,1024,2048)])
for h in (40,300,2600):
    print(f" h {h}: ratio",[round(math.sqrt(1+h/n),3) for n in (256,512,1024,2048)])
