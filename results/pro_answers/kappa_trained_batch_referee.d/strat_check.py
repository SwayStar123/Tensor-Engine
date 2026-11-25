import numpy as np, json, glob
D="/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/"
BINS=np.array([0,1,2,3,5,9,17,33,65,129,257,513,10**9])
P=np.array(json.load(open(D+"strata.json"))["8192"]["P"])
bs=[dict(np.load(f)) for f in sorted(glob.glob(D+"runs/h256/batch_*.npz"))]
for z in bs: z["b_norm"]=z["b_norm_coh"]+z["b_perp"]
J=len(P)
def est(bs,key):
    s=[np.searchsorted(BINS,z["count"],side="right")-1 for z in bs]
    allv=np.concatenate([z[key] for z in bs]); alls=np.concatenate(s)
    f=np.array([(alls==j).mean() for j in range(J)])
    m=np.array([allv[alls==j].mean() if (alls==j).any() else 0 for j in range(J)])
    plain=np.mean([z[key].mean() for z in bs])
    return plain,(P*m).sum(),f,m
for key in ("a_out","b_out","a_norm","b_norm"):
    pl,st,f,m=est(bs,key)
    print(key,"plain",pl,"strat",st,"gap",pl-st,"sum (f-P)m",((f-P)*m).sum())
pl,st,f,m=est(bs,"b_out")
print("fhat",np.round(f,4)); print("P   ",np.round(P,4)); print("(f-P)*m b_out",np.round((f-P)*m,3))
# per batch top-stratum fraction
for z in bs:
    s=np.searchsorted(BINS,z["count"],side="right")-1
    print("batch fracs top2", round((s==10).mean(),4), round((s==9).mean(),4), "b_out",round(z["b_out"].mean(),2),"a_out",round(z["a_out"].mean(),3))
# per-batch control-variate: regress batch mean on its top-stratum excess
fr=np.array([[ (np.searchsorted(BINS,z["count"],side="right")-1==j).mean() for j in range(J)] for z in bs])
for key in ("a_out","b_out"):
    y=np.array([z[key].mean() for z in bs]); x=(fr-P)@np.array(est(bs,key)[3])
    print(key,"batch means",np.round(y,3),"predicted freq excess",np.round(x,3),"y-x",np.round(y-x,3),"mean(y-x)",(y-x).mean(),"sd",(y-x).std(ddof=1)/np.sqrt(len(y)), "plain sd", y.std(ddof=1)/np.sqrt(len(y)))
# Monte Carlo: how variable is the top-stratum fraction of held tokens across step batches (exact under law)?
c=np.load(D+"data/counts.npy").astype(float); p=c/c.sum()
rng=np.random.default_rng(0); tops=[]
for t in range(400):
    cnt=rng.multinomial(8192,p); tops.append(p[(cnt>=257)&(cnt<513)].sum())
print("cond. top-stratum mass over step batches: mean",np.mean(tops),"sd",np.std(tops))
print("--- jackknife bias of each estimator")
for key in ("a_out","b_out","a_norm"):
    for k,name in ((0,"plain"),(1,"strat")):
        full=est(bs,key)[k]; loo=np.array([est(bs[:i]+bs[i+1:],key)[k] for i in range(len(bs))])
        print(key,name,"full",round(full,5),"jk bias",round((len(bs)-1)*(loo.mean()-full),5))
# held top-stratum excess: decompose into held-id noise vs step-count crossing
for z in bs:
    pass
