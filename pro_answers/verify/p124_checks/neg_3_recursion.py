import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
rng=np.random.default_rng(4)
chk("N_k=(2k-1)!!: N_4=105",len(P(4)[0])==105 and len(P(3)[0])==15,N3=len(P(3)[0]),N4=len(P(4)[0]))
# (72) via recursion k=2
g=9.0; cs,Ts=solve(4,g)
chk("recursion k=2 reproduces (72)",np.allclose(cs[2],[(g-2)/(g*(g-1)*(g-3)),1/(g*(g-1)*(g-3)),1/(g*(g-1)*(g-3))]),c=str(cs[2]))
# single Wishart MC, E tr W^-k
def hill(x,kfrac=0.01):
    x=np.sort(x)[::-1]; k=max(int(len(x)*kfrac),50); return 1/np.mean(np.log(x[:k]/x[k]))
def wish_mc(d,g,nd,kmax,batch=20000):
    e=d+g; out=[]
    for _ in range(nd//batch):
        A=rng.standard_normal((batch,d,e)); W=A@A.transpose(0,2,1)
        ev=np.linalg.eigvalsh(W)
        out.append(np.stack([(ev**-k).sum(1) for k in range(1,kmax+1)],1))
    return np.concatenate(out)
for (d,g,nd) in [(4,16,400000),(6,12,400000),(4,10,400000),(5,8,400000)]:
    a=wish_mc(d,g,nd,4); 
    cs,_=solve(4,float(g))
    for k in (1,2,3,4):
        ex=single_moment(k,g,d,cs); m=a[:,k-1].mean(); se=a[:,k-1].std()/np.sqrt(len(a))
        finite_var = g>4*k-1+0  # variance of tr W^-k needs g>2*(2k)-1
        h=hill(a[:,k-1]); tag=f"d={d} g={g} k={k}"
        if g>2*k-1:
            if finite_var: zchk("E trW^-k "+tag,ex,m,se)
            elif g<=2*k: print('   INFO (mean marginally finite, MC unreliable, not counted)',tag,'value',ex,'mc',m,'se',se,'hill',h)
            else:
                # infinite variance: compare using wider tolerance, flag
                ok=abs(m/ex-1)<0.1
                chk("E trW^-k "+tag+" (HEAVY TAIL: variance infinite, mean-only check, tol 10%)",ok,value=ex,mc=m,se=se,z=(m-ex)/se,hill_alpha=h,tail_index_theory=(g+1)/(k)) 
# k=1,2 known exact for sanity
for d,g in [(4,16)]:
    cs,_=solve(2,float(g))
    chk("E trW^-1 = d/(g-1)",abs(single_moment(1,g,d,cs)-d/(g-1))<1e-12)
    ex2=((g-2)*d+d+d*d)/(g*(g-1)*(g-3))
    chk("E trW^-2 = ((g-2)d+d+d^2)/(g(g-1)(g-3)) (from (72) contracted)",abs(single_moment(2,g,d,cs)-ex2)<1e-12,value=ex2)
# large-g sanity: E tr U^k -> d/g^k
for k in (3,4):
    cs,_=solve(4,1e6); v=single_moment(k,1e6,3,cs); chk(f"large-g E trU^{k} -> d g^-k",abs(v*1e6**k/3-1)<1e-4,ratio=v*1e6**k/3)
# product MC at g=16 flat and nonflat, real G
def prod_mc(m,n,K,Gam,S,nd,d,e,f,ks=(3,4),batch=5000):
    Gh=np.linalg.cholesky(Gam).T; Sh=np.linalg.cholesky(S).T; vals=[]
    for _ in range(nd//batch):
        Z1=rng.standard_normal((batch,m,K)); Z2=rng.standard_normal((batch,n,K))
        G=(Z1@Gh)@(Z2@Sh).transpose(0,2,1)
        s=np.linalg.svd(G,compute_uv=False)[:,:d]**2/(e*f)
        vals.append(np.stack([(s**-k).mean(1) for k in ks],1))
    a=np.concatenate(vals); return a
for name,d,e,f,nonflat,nd in [("flat d=6 e=f=22 (g=16)",6,22,22,False,200000),("nonflat d=6 e=20,f=24",6,20,24,True,200000),("flat d=5 e=17 f=20 (g=12,15)",5,17,20,False,200000)]:
    K=d
    if nonflat:
        A=rng.standard_normal((K,K)); Gam=A@A.T/K+0.3*np.eye(K); B=rng.standard_normal((K,K)); S=B@B.T/K+0.3*np.eye(K)
    else: Gam=S=np.eye(K)
    D0=np.linalg.eigvals(Gam@S).real; lam=1/D0; tr=[None]+[(lam**j).sum() for j in range(1,9)]
    a=prod_mc(e,f,K,Gam,S,nd,d,e,f)
    for i,k in enumerate((3,4)):
        ex=product_moment(k,e-d,f-d,d,e,f,tr); m=a[:,i].mean(); se=a[:,i].std()/np.sqrt(len(a))
        ge,gf=e-d,f-d
        heavy = min(ge,gf)<=4*k-1
        if heavy: chk(f"{name} E(1/d)trZ^-{k} (heavy tail, 10% tol)",abs(m/ex-1)<0.1,value=ex,mc=m,se=se,z=(m-ex)/se,hill=hill(a[:,i]))
        else: zchk(f"{name} E(1/d)trZ^-{k}",ex,m,se)
        # control: free-type value ignoring finite-size, flat only: use (ge,gf)->huge
    # control: using wrong gaps (g+1) must fire
    ex_w=product_moment(3,e-d+1,f-d+1,d,e,f,tr); m=a[:,0].mean(); se=a[:,0].std()/np.sqrt(len(a))
    chk(f"{name} control (gap+1) fires",abs(m-ex_w)/se>6,z=(m-ex_w)/se)
# conditioning
for k in (2,3,4):
    for g in (8.0,12.0,30.0):
        if g<=2*k-1: continue
        cs,Ts=solve(k,g); T,b=Ts[k]; N=T.shape[0]
        rowsum=np.abs(T).sum(1).max(); colsum=np.abs(T).sum(0).max()
        isperm=all(np.abs(T-0).sum()>0 for _ in [0])
        A=(g-1)*np.eye(N)-T
        ninf=np.linalg.norm(A,np.inf)*np.linalg.norm(np.linalg.inv(A),np.inf)
        bound=(g-1+2*(k-1))/(g-1-2*(k-1))
        chk(f"(77) k={k} g={g}: ||T||_inf=2(k-1) and kappa<=bound",abs(rowsum-2*(k-1))<1e-12 and ninf<=bound+1e-9,normT=rowsum,kappa=ninf,bound=bound)
        # Neumann (78)
        c=np.linalg.solve(A,b); rho=2*(k-1)/(g-1)
        s=np.zeros(N); term=b/(g-1); okall=True; worst=0
        for n in range(0,12):
            s=s+term; term=T@term/(g-1)
            err=np.abs(c-s).max(); bd=np.abs(b).max()/(g-2*k+1)*rho**(n+1)  # after n+1 terms
            # (78) written with N terms: remainder after N terms <= ||b||/(g-2k+1) rho^N
            worst=max(worst,err/bd) if bd>0 else worst
        chk(f"(78) k={k} g={g}: Neumann remainder <= bound (max err/bound)",worst<=1+1e-9,worst_ratio=worst)
# permutation check for T_k: sum of 2(k-1) permutation matrices
for k in (2,3,4):
    T,_=build(k)
    chk(f"T_{k} has all row/col sums = 2(k-1) (sum of 2(k-1) perms)",np.allclose(T.sum(0),2*(k-1)) and np.allclose(T.sum(1),2*(k-1)),rows=T.sum(1).min())
chk("(79) k=4,g=8: kappa bound 13",abs((7+6)/(7-6)-13)<1e-12,bound=13.0)
cs,Ts=solve(4,8.0); T,b=Ts[4]; A=7*np.eye(105)-T
chk("(79) actual kappa_inf(k=4,g=8)<=13",np.linalg.norm(A,np.inf)*np.linalg.norm(np.linalg.inv(A),np.inf)<=13+1e-9,kappa=np.linalg.norm(A,np.inf)*np.linalg.norm(np.linalg.inv(A),np.inf))
done()
