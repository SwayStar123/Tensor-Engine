import numpy as np,sys
SP="<scratch>"
p=np.load(SP+"/work/DATA/unigram.npy").astype(np.float64); p/=p.sum()
P=262144
for n in (256,1024):
    res={"white":[],"mean":[],"mix":[],"rare":[]}
    for seed in range(24):
        rng=np.random.default_rng(1000*n+seed)
        c=rng.multinomial(P,p); idx=np.nonzero(c)[0]; c=c[idx].astype(float)
        X=rng.standard_normal((len(idx),n)); X*=np.sqrt(n)/np.linalg.norm(X,axis=1,keepdims=True)   # rmsnorm rows
        prof={"white":rng.standard_normal(len(c))*np.sqrt(c),
              "mean":c.copy(),
              "mix":c*0.05+rng.standard_normal(len(c))*np.sqrt(c),
              "rare":rng.standard_normal(len(c))*np.sqrt(c)/c**0.5*10}   # rare-token weighted noise
        for k,D in prof.items():
            Rtok=(c*D*D).sum()/(P*(D*D).sum())
            g=D@X; Xg=X@g
            Rraw=(c*Xg*Xg).sum()/((g@g)*(c*n).sum())
            res[k].append((n*(Rraw-Rtok)/(1-Rtok),1/Rtok))
        del X
    for k,v in res.items():
        a=np.array(v); print(f"n={n} {k:5s} n(Rraw-Rtok)/(1-Rtok) = {a[:,0].mean():.3f} ± {a[:,0].std()/np.sqrt(len(a)):.3f} (sd {a[:,0].std():.2f})  P_tok {a[:,1].mean():.1f}",flush=True)
