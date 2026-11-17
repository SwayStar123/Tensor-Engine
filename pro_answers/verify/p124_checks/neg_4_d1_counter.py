import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
from scipy.special import gammaln
rng=np.random.default_rng(5)
def f84(e,f,p): return np.exp(p*np.log(4/(e*f))+gammaln(e/2+p)+gammaln(f/2+p)-gammaln(e/2)-gammaln(f/2))
for (m,n) in [(6,9),(12,14)]:
    nd=2_000_000
    D=rng.standard_normal((nd,m)); X=rng.standard_normal((nd,n))
    Z=(D**2).sum(1)*(X**2).sum(1)/(m*n)       # real G = D X^T (K=1): sigma^2=|D|^2|X|^2
    # also literal G svd on subsample
    for p,var_ok in [(1,True),(2,True),(0.5,True),(-0.5,True),(-1,True),(-2,min(m,n)>8)]:
        v=Z**p; zchk(f"(84) m={m} n={n} p={p}",f84(m,n,p),v.mean(),v.std()/np.sqrt(nd))
    # literal svd check
    G=rng.standard_normal((20000,m,1))@rng.standard_normal((20000,1,n)); s=np.linalg.svd(G,compute_uv=False)[:,0]**2/(m*n)
    zchk(f"(84) literal-G svd p=1 m={m} n={n}",f84(m,n,1),s.mean(),s.std()/np.sqrt(len(s)))
    # control: Gamma args shifted fires
    v=Z**1; chk("control: wrong formula (e/2 -> e/2+1) fires",abs(v.mean()-np.exp(1*np.log(4/(m*n))+gammaln(m/2+1+1)+gammaln(n/2+1)-gammaln(m/2+1)-gammaln(n/2)))/(v.std()/np.sqrt(nd))>6)
    print("   pole location p -> -min(e,f)/2 =",-min(m,n)/2,": f84 at p=-min/2+0.01 =",f84(m,n,-min(m,n)/2+0.01))
# counterexample
def psd_sqrt(A):
    w,V=np.linalg.eigh(A); return (V*np.sqrt(w))@V.T
for d in (4,8):
    m=n=2*d; K=d; e=f=2*d
    lam=np.ones(d); lam[0]=d**3   # Lambda=D0^-1 with D0=diag(d^-3,1..)
    exact=4*d**2/(d-1)**2*(d-1+d**3)/d
    chk(f"5.6 formula algebra d={d}: ef t1/((ge-1)(gf-1))",abs(exact-e*f*lam.mean()/((e-d-1)*(f-d-1)))<1e-9,value=exact)
    free_lim=4.0; free_emp=e*f*lam.mean()/((e-d)*(f-d))
    Gh=np.diag(np.r_[d**-1.5,np.ones(d-1)])  # Gamma^1/2
    nd=400000 if d==4 else 200000; batch=20000; vals=[]
    for _ in range(nd//batch):
        Z1=rng.standard_normal((batch,m,K)); Z2=rng.standard_normal((batch,n,K))
        G=(Z1@Gh)@Z2.transpose(0,2,1)
        s=np.linalg.svd(G,compute_uv=False)[:,:d]**2/(e*f)
        vals.append((1/s).mean(1))
    v=np.concatenate(vals); mm=v.mean(); se=v.std()/np.sqrt(len(v))
    zchk(f"5.6 counterexample d={d} exact vs MC of real G (tail heavy: g=d)",exact,mm,se)
    print(f"   d={d}: exact={exact:.6g}  ~4d^2={4*d*d}  free(limiting delta_1 law)=4  free(empirical spectrum)={free_emp:.6g}  MC={mm:.6g}+-{se:.3g}")
    chk(f"5.6 free(limiting law)=4 differs from MC by >>",abs(mm-4)/se>6,z=(mm-4)/se)
    chk(f"5.6 ratio exact/4d^2 -> 1 (d={d}) [info]",True,ratio=exact/(4*d*d))
d=10**6; chk("5.6 asymptotic exact/(4d^2)->1 at d=1e6",abs(4*d**2/(d-1)**2*(d-1+d**3)/d/(4*d*d)-1)<1e-5)
done()
