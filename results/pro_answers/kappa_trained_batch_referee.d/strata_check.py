import numpy as np
from scipy.special import gammaln
D="/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/data/"
c=np.load(D+"counts.npy").astype(np.float64)
s=np.load(D+"stream.npy",mmap_mode="r")
bc=np.bincount(np.asarray(s),minlength=50304)
print("counts==bincount(stream):",np.array_equal(bc,c.astype(np.int64)), c.sum(), len(c))
p=c[c>0]/c.sum()
print("support",len(p),"sum p2",(p*p).sum(),"pmax",p.max())
for N in (8192,262144):
    # direct: P(absent)=sum p (1-p)^N
    print(N,"P0",np.sum(p*np.exp(N*np.log1p(-p))))
    # full pmf by log-space for n up to 2000
    n=np.arange(0,4000)
    lp=gammaln(N+1)-gammaln(n+1)[None,:]-gammaln(N-n+1)[None,:]+n[None,:]*np.log(p)[:,None]+(N-n)[None,:]*np.log1p(-p)[:,None]
    pmf=(p[:,None]*np.exp(lp)).sum(0)
    bins=[0,1,2,3,5,9,17,33,65,129,257,513,4000]
    print(" ".join(f"{pmf[a:b].sum():.5f}" for a,b in zip(bins[:-1],bins[1:])), "total",pmf.sum())
# Monte Carlo check at N=8192
rng=np.random.default_rng(1)
pf=c/c.sum(); cdf=np.cumsum(pf)
hits=[]
for t in range(200):
    step=np.searchsorted(cdf,rng.random(8192)); held=np.searchsorted(cdf,rng.random(256))
    cnt=np.bincount(step,minlength=50304); hits.append(np.mean(cnt[held]==0))
print("MC P0",np.mean(hits),np.std(hits)/np.sqrt(200))
