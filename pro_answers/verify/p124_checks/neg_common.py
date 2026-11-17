import numpy as np, itertools
from fractions import Fraction
FAILS=0
def chk(name, ok, **kw):
    global FAILS
    if not ok: FAILS+=1
    print(("PASS " if ok else "FAIL ")+name+" "+" ".join(f"{k}={v:.8g}" if isinstance(v,(float,np.floating)) else f"{k}={v}" for k,v in kw.items()))
def zchk(name, val, mean, se, zmax=4.0, relmax=None):
    z=(mean-val)/se if se>0 else 0.0
    ok=abs(z)<zmax and (relmax is None or abs(mean/val-1)<relmax)
    chk(name, ok, value=val, mc=mean, se=se, z=z, rel=mean/val-1)
def done():
    print(f"FAILS: {FAILS}")
def pairings(items):
    items=list(items)
    if not items: return [()]
    a=items[0]; out=[]
    for i in range(1,len(items)):
        b=items[i]; rest=items[1:i]+items[i+1:]
        for p in pairings(rest): out.append(((a,b),)+p)
    return [tuple(sorted(tuple(sorted(x)) for x in p)) for p in out]
_P={}
def P(k):
    if k not in _P:
        L=pairings(range(2*k)); _P[k]=(L,{p:i for i,p in enumerate(L)})
    return _P[k]
def build(k):
    """returns T (permutation sum) and function to build b from c_{k-1}"""
    L,idx=P(k); N=len(L)
    T=np.zeros((N,N)); 
    for r in range(1,k):
        for sw in (0,1):
            names=[0,2*r+sw,1,2*r+1-sw]
            for s in range(1,k):
                if s!=r: names+= [2*s,2*s+1]
            for pi,p in enumerate(L):
                q=tuple(sorted(tuple(sorted((names[x],names[y]))) for x,y in p))
                T[idx[q],pi]+=1
    Lp,idp=P(k-1)
    bmap=np.zeros((N,len(Lp)))
    for j,p in enumerate(Lp):
        q=tuple(sorted(((0,1),)+tuple((x+2,y+2) for x,y in p)))
        bmap[idx[q],j]=1
    return T,bmap
def solve(kmax,g):
    cs=[np.array([1.0])]; Ts=[None]
    for k in range(1,kmax+1):
        T,bm=build(k); N=T.shape[0]
        b=bm@cs[-1]
        cs.append(np.linalg.solve((g-1)*np.eye(N)-T,b)); Ts.append((T,b))
    return cs,Ts
def uf_classes(nv,edges):
    par=list(range(nv))
    def f(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for a,b in edges: par[f(a)]=f(b)
    from collections import Counter
    return Counter(f(i) for i in range(nv))
def single_moment(k,g,d,cs=None):
    """E tr U^k for U=W^-1 (d x d, g=e-d)"""
    L,_=P(k)
    if cs is None: cs,_=solve(k,g)
    c=cs[k]; tot=0.0
    for p,cp in zip(L,c):
        edges=[]
        for x,y in p:
            vx=(x//2+(x%2))%k; vy=(y//2+(y%2))%k
            edges.append((vx,vy))
        tot+=cp*d**len(uf_classes(k,edges))
    return tot
def product_moment(k,ge,gf,d,e,f,lam_tr):
    """E (1/d) tr Z^-k ; lam_tr[j]=tr Lambda^j (j>=1)"""
    L,_=P(k); ce=solve(k,ge)[0][k]; cf=ce if gf==ge else solve(k,gf)[0][k]
    # var index: i_r=2r, j_r=2r+1 ; e slots same; f slot 2r->var 2r+1, slot 2r+1->var (2r+2)%2k
    ee=[[(x,y) for x,y in p] for p in L]
    fe=[[((x if False else 0),0) for x,y in p] for p in L]
    fmap=lambda s: (2*(s//2)+1) if s%2==0 else (2*(s//2)+2)%(2*k)
    # group by cycle type
    from collections import defaultdict
    cache={}
    tot=0.0
    for pe,a in zip(L,ce):
        for pf,b in zip(L,cf):
            edges=list(pe)+[(fmap(x),fmap(y)) for x,y in pf]
            cl=uf_classes(2*k,edges)
            w=1.0
            for s in cl.values(): w*=lam_tr[s//2]
            tot+=a*b*w
    return (e*f)**k*tot/d
