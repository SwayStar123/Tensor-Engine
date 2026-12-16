import sys,pickle,numpy as np
pre,lr=sys.argv[1],sys.argv[2]
STEPS=(1,2,4,8,16,32,64,128,256,512)
ROWS=[("forward","mid"),("forward","split"),("forward","W_out"),("delta","merge"),("delta","mid.down"),("delta","mid.res"),("delta","split"),("delta","W_out"),("grad","mid.res"),("grad","mid")]
def slope(ratios,vals):
    x=np.log(ratios); s=[np.polyfit(x,np.log(vals[:,k]),1)[0] for k in range(vals.shape[1])]
    return np.mean(s),np.std(s,ddof=1)/np.sqrt(len(s)) if len(s)>1 else 0
for arm in "AB":
    D=pickle.load(open(f"{pre}_{arm}_{lr}.pkl","rb")); ratios=sorted(D[1].keys())
    print(f"\n=== {pre} arm {arm} lr {lr} ratios {ratios}: slopes over t (mean+-SE), per step")
    print("row".ljust(24)+"".join(f"{s:>13}" for s in STEPS))
    def get(step,key): return np.array([D[step][r][key] for r in ratios],float)
    for key in ROWS+[("ratio","dmid.down/fwdmid"),("ratio","dW_out/fwdW_out")]:
        line=(key[0]+" "+key[1]).ljust(24)
        for s in STEPS:
            try:
                v=get(s,key) if key[0]!="ratio" else (get(s,("delta","mid.down"))/get(s,("forward","mid")) if "mid" in key[1] else get(s,("delta","W_out"))/get(s,("forward","W_out")))
            except KeyError: line+=f"{'n/a':>13}"; continue
            if not np.isfinite(v).all(): line+=f"{'NaN/inf':>13}"; continue
            if (v<=0).any(): line+=f"{'zero':>13}"; continue
            m,se=slope(ratios,v); line+=f"{m:+.2f}+-{se:.2f}".rjust(13)
        print(line)
    nonf=[(s,r) for s in STEPS for r in ratios for k,v in D[s][r].items() if not np.isfinite(v).all()]
    print("nonfinite (step,ratio):",sorted(set(nonf)) or "none")
    for key in (("forward","W_out"),("forward","mid")):
        print("raw RMS mean over seeds",key)
        for r in (ratios[0],ratios[-1]):
            print("  ratio",r,{s:round(float(np.mean(D[s][r][key])),4) for s in (1,16,128,512)})
