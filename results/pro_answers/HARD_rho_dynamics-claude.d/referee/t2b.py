# Is the time-1 backward vector delta^1_{l'+1} correlated with OTHER blocks' init noise g^0_l = W2_l(0) phi(z^0_l)?
# (At time 0 it is not.) Then the T=2 drift of block l' (along sign(delta^1_{l'+1})) is not orthogonal to noise_l.
import numpy as np, sys
def run(n,L,c,eta1,eta2,y=1.0,s1=1.2,s2=1.3,q0=1.0,seed=0):
    g=np.random.default_rng(seed)
    h1=g.normal(0,np.sqrt(q0),n); r=g.normal(0,1,n)
    W1=[g.normal(0,s1/np.sqrt(n),(n,n)) for _ in range(L)]
    W2=[g.normal(0,s2/np.sqrt(n),(n,n)) for _ in range(L)]
    W20=[w.copy() for w in W2]
    out=[]
    for t in range(2):
        h=h1.copy(); cache=[]
        for l in range(L):
            s=np.sqrt((h**2).mean()); v=h/s; z=W1[l]@v; a=np.maximum(z,0); gl=W2[l]@a
            cache.append((s,v,z,a,gl)); h=h+c*gl
        if t==0: g0=[cc[4].copy() for cc in cache]
        s=np.sqrt((h**2).mean()); v=h/s; f=(r@v)/n; chi=np.sign(f-y)
        d=(r-v*(v@r)/n)/s
        dl=[None]*L
        for l in reversed(range(L)):
            sl,vl,z,a,_=cache[l]; dl[l]=d.copy()
            dz=(z>0)*(W2[l].T@d)
            G2=np.sign(d)[:,None]*np.sign(a)[None,:]; G1=np.sign(dz)[:,None]*np.sign(vl)[None,:]
            dv=W1[l].T@dz; d=d+c*(dv-vl*(vl@dv)/n)/sl
            if t==0: W1[l]-=eta1/n*chi*G1; W2[l]-=eta2/n*chi*G2
        cos=np.array([[ (g0[l]@np.sign(dl[lp]))/n/np.sqrt((g0[l]**2).mean()) for lp in range(L)] for l in range(L)])
        out.append((f,cos))
    return out
n=int(sys.argv[1]); L=6; c=L**-.5
acc=[]
for sd in range(3):
    o=run(n,L,c,.5,.7,seed=sd)
    off0=o[0][1][~np.eye(L,dtype=bool)].mean(); off1=o[1][1][~np.eye(L,dtype=bool)].mean()
    print(n,sd,"f0,f1=",round(o[0][0],3),round(o[1][0],3),"mean offdiag <g0_l,sign(delta^t_{l'+1})>/|g0|: t=0:",round(off0,4)," t=1:",round(off1,4))
    acc.append(o[1][1])
print(np.round(np.mean(acc,0),3))
