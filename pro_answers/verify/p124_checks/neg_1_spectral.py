import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
rng=np.random.default_rng(1)
def psd_sqrt(A):
    w,V=np.linalg.eigh(A); return (V*np.sqrt(np.clip(w,0,None)))@V.T
def real_moments(m,n,K,Gam,S,nd,d,e,f,batch=2000):
    Gh=psd_sqrt(Gam); Sh=psd_sqrt(S); T=Gh@Sh
    acc=[]
    for _ in range(nd//batch):
        Z1=rng.standard_normal((batch,m,K)); Z2=rng.standard_normal((batch,n,K))
        Dl=Z1@Gh; X=Z2@Sh; G=Dl@X.transpose(0,2,1)
        s=np.linalg.svd(G,compute_uv=False)[:,:d]**2/(e*f)
        acc.append(np.stack([(s**j).mean(1) for j in (1,2,3)],1))
    a=np.concatenate(acc); return a.mean(0),a.std(0)/np.sqrt(len(a))
def rep_moments(D0,e,f,nd,power=1.0,swap=False,batch=2000):
    d=len(D0); Dh=np.diag(D0**(0.5*power)); acc=[]
    ee,ff=(f,e) if swap else (e,f)
    for _ in range(nd//batch):
        A=rng.standard_normal((batch,d,ee)); B=rng.standard_normal((batch,d,ff))
        We=A@A.transpose(0,2,1); Wf=B@B.transpose(0,2,1)
        M=np.linalg.cholesky(We)  # We=LL^T ; eig(L^T Dh Wf Dh L) same as We^1/2.. rep
        Y=M.transpose(0,2,1)@Dh@Wf@Dh@M
        s=np.linalg.eigvalsh(Y)/(e*f)
        acc.append(np.stack([(s**j).mean(1) for j in (1,2,3)],1))
    a=np.concatenate(acc); return a.mean(0),a.std(0)/np.sqrt(len(a))
def rndpsd(k,r=None,cond=1):
    A=rng.standard_normal((k,k)); M=A@A.T/k+0.3*np.eye(k)
    if r is not None:
        Q=np.linalg.qr(rng.standard_normal((k,k)))[0]; w=np.zeros(k); w[:r]=rng.uniform(0.3,3,r); M=(Q*w)@Q.T
    return M
ND=40000
cases=[("K>d rank-def m7 n9 K12 rank4",7,9,12,4),("K=d general m8 n10 K5",8,10,5,5)]
for name,m,n,K,rk in cases:
    Gam=rndpsd(K,r=rk if rk<K else None); S=rndpsd(K)
    if rk<K:
        pass
    T=psd_sqrt(Gam)@psd_sqrt(S)
    sv=np.linalg.svd(T,compute_uv=False)**2; D0=sv[:rk]; assert (sv[rk:]<1e-10).all()
    d=rk; e,f=m,n
    R,Rs=real_moments(m,n,K,Gam,S,ND,d,e,f)
    P1,Ps=rep_moments(D0,e,f,ND)
    for j in range(3):
        se=np.hypot(Rs[j],Ps[j]); zchk(f"{name} moment{j+1} real-vs-rep",P1[j],R[j],se)
    # controls
    W1,Ws=rep_moments(D0,e,f,ND,power=2.0)   # wrong: D0 replaced by squared (non-squared-sv misuse)
    W2,Ws2=rep_moments(D0,e,f,ND,power=0.5)
    z1=max(abs(R[j]-W1[j])/np.hypot(Rs[j],Ws[j]) for j in range(3))
    z2=max(abs(R[j]-W2[j])/np.hypot(Rs[j],Ws2[j]) for j in range(3))
    chk(f"{name} control(D0->D0^2) fires",z1>6,maxz=z1)
    chk(f"{name} control(D0->D0^1/2, i.e. singular values not squared) fires",z2>6,maxz=z2)
done()
