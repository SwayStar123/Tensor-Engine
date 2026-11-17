import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
from fractions import Fraction as Fr
import numpy as np
rng=np.random.default_rng(2)
def f68(e,f,d,t1):
    ge,gf=e-d,f-d; return e*f/((ge-1)*(gf-1))*t1
def b(g): return 1/(g*(g-1)*(g-3))
def f70(e,f,d,t1,t2):
    ge,gf=e-d,f-d
    return (e*f)**2*b(ge)*b(gf)*(((ge-1)*(gf-1)+2)*t2+(ge+gf-3)*d*t1**2)
def f71(e,f,d,t1,t2):
    ge,gf=e-d,f-d
    return (e*f)**2/(ge**3*gf**3)*(ge*gf*t2+d*(ge+gf)*t1**2)
def free2_indep(e,f,d,t1,t2):
    # free probability: phi(a m a m), a=ef-scaled inverse MP... alpha=e/ge, beta=f/gf
    al,be=e/(e-d),f/(f-d)
    pm=t1*be; pm2=t2*be**2+t1**2*(be**3-be**2)
    return (e*f)**2*(al**3*pm**2+al**2*pm2-al**2*pm**2)/(e*f)**2*(e*f)**2/(e*f)**2
def free2_indep2(e,f,d,t1,t2):
    # Z^-1 = (alpha-scaled): phi normalised, Z=W_e W_f/(ef); a=(W_e/e)^-1 etc. Z^-2 trace = phi(a m a m) with m=Lam^1/2 b Lam^1/2
    al,be=e/(e-d),f/(f-d)
    pm=t1*be; pm2=t2*be**2+t1**2*(be**3-be**2)
    return al**3*pm**2+al**2*pm2-al**2*pm**2
# --- (a) exact formulas vs recursion contraction and vs MC of real G
def mc_real(m,n,K,Gam,S,nd,d,e,f,pw=(-1,-2),batch=4000):
    Gh=np.linalg.cholesky(Gam).T; Sh=np.linalg.cholesky(S).T  # rows of Z1@Gh have cov Gam
    vals=[]
    for _ in range(nd//batch):
        Z1=rng.standard_normal((batch,m,K)); Z2=rng.standard_normal((batch,n,K))
        G=(Z1@Gh)@(Z2@Sh).transpose(0,2,1)
        s=np.linalg.svd(G,compute_uv=False)[:,:d]**2/(e*f)
        vals.append(np.stack([(s**p).mean(1) for p in pw],1))
    a=np.concatenate(vals); return a.mean(0),a.std(0)/np.sqrt(len(a))
shapes=[("flat24,24,12",24,24,12,False),("flat40,48,24",40,48,24,False),("flat32,40,16",32,40,16,False),("nonflat24,24,12",24,24,12,True),("nonflat32,40,16",32,40,16,True)]
for name,m,n,K,nf in shapes:
    d=K; e,f=m,n
    if nf:
        A=rng.standard_normal((K,K)); Gam=A@A.T/K+0.2*np.eye(K); B=rng.standard_normal((K,K)); S=B@B.T/K+0.2*np.eye(K)
    else: Gam=S=np.eye(K)
    D0=np.linalg.eigvalsh(np.linalg.cholesky(Gam).T@S@np.linalg.cholesky(Gam))  # eig(Gam^1/2 S Gam^1/2) up to similarity: eig(L^T S L)=eig(S L L^T)=eig(S Gam)
    assert abs(np.sort(np.linalg.eigvals(Gam@S).real)-D0).max()<1e-8
    lam=1/D0; tr=[None]+[ (lam**j).sum() for j in range(1,7)]
    t1,t2=tr[1]/d,tr[2]/d
    x68=f68(e,f,d,t1); x70=f70(e,f,d,t1,t2)
    r1=product_moment(1,e-d,f-d,d,e,f,tr); r2=product_moment(2,e-d,f-d,d,e,f,tr)
    chk(name+" (68) vs recursion-contraction",abs(r1/x68-1)<1e-9,formula=x68,recursion=r1)
    chk(name+" (70) vs recursion-contraction",abs(r2/x70-1)<1e-9,formula=x70,recursion=r2)
    (m1,m2),(s1,s2)=mc_real(m,n,K,Gam,S,80000,d,e,f)
    zchk(name+" (68) vs MC of real G",x68,m1,s1)
    zchk(name+" (70) vs MC of real G",x70,m2,s2)
    # controls: free value and +2->+1 variant must fire (flat shapes)
    fr1=e*f*t1/((e-d)*(f-d)); fr2=f71(e,f,d,t1,t2)
    chk(name+" control: free(-1) vs MC fires",abs(m1-fr1)/s1>6,z=(m1-fr1)/s1,free=fr1)
    w70=(e*f)**2*b(e-d)*b(f-d)*(((e-d-1)*(f-d-1)+1)*t2+(e-d+f-d-3)*d*t1**2)
    print("   info mu-2: exact",x70,"free(71)",fr2,"MC",m2,"+-",s2,"z_vs_free",(m2-fr2)/s2,"wrong(+1) z",(m2-w70)/s2)
# --- (b) free value (71): independent algebra + large-d MC with nonflat D0
for (d,ge,gf) in [(200,200,300),(160,120,160)]:
    e,f=d+ge,d+gf
    D0=rng.uniform(0.5,3,d); lam=1/D0; t1=lam.mean(); t2=(lam**2).mean()
    chk(f"(71) vs independent free-prob algebra d={d}",abs(f71(e,f,d,t1,t2)-free2_indep2(e,f,d,t1,t2)*(1))/f71(e,f,d,t1,t2)<1e-12 or abs(f71(e,f,d,t1,t2)/(e*f)**2*(e*f)**2-free2_indep2(e,f,d,t1,t2))<1e-9*1,f71=f71(e,f,d,t1,t2),free_alg=free2_indep2(e,f,d,t1,t2))
    vals=[]
    for _ in range(300):
        Ae=rng.standard_normal((d,e)); Bf=rng.standard_normal((d,f)); Dh=np.sqrt(D0)
        We=Ae@Ae.T; Wf=Bf@Bf.T
        Y=(Dh[:,None]*Wf*Dh[None,:])@We/(e*f)
        ev=np.linalg.eigvals(Y).real
        vals.append((np.mean(1/ev),np.mean(1/ev**2)))
    v=np.array(vals); mm=v.mean(0); se=v.std(0)/np.sqrt(len(v))
    zchk(f"large-d MC mu-1 vs exact (68) d={d}",f68(e,f,d,t1),mm[0],se[0])
    print(f"   d={d}: free mu-1={e*f*t1/(ge*gf):.6g}, exact(68)={f68(e,f,d,t1):.6g}, ratio exact/free={f68(e,f,d,t1)/(e*f*t1/(ge*gf)):.5f}=1/((1-1/ge)(1-1/gf))={1/((1-1/ge)*(1-1/gf)):.5f}")
    ex2=f70(e,f,d,t1,t2)
    print(f"   d={d}: MC mu-2={mm[1]:.6g}+-{se[1]:.2g}; free(71)={f71(e,f,d,t1,t2):.6g}; exact(70)={ex2:.6g}; free(71)-with-minus-t1^2-variant={f71(e,f,d,t1,t2)-(e*f)**2/((e-d)**3*(f-d)**3)*d*(e-d+f-d)*t1**2*0:.6g}")
    zchk(f"large-d MC mu-2 vs exact (70) d={d}",ex2,mm[1],se[1],relmax=0.02)
    chk(f"large-d: |MC-free(71)| larger than |MC-exact| (finite-size correction visible) d={d}",abs(mm[1]-f71(e,f,d,t1,t2))>abs(mm[1]-ex2),free=f71(e,f,d,t1,t2))
# --- (c) (73),(74) exact rationals
rngl=np.random.default_rng(3)
for _ in range(5):
    d=int(rngl.integers(3,30)); e=d+int(rngl.integers(5,40)); f=d+int(rngl.integers(5,40))
    lam=rngl.uniform(0.2,5,d); t1=lam.mean(); t2=(lam**2).mean(); th=d*t1**2/t2
    ge,gf=e-d,f-d
    ratio=f70(e,f,d,t1,t2)/f71(e,f,d,t1,t2)
    r73=(1-(ge+gf+3*th-3)/(ge*gf+th*(ge+gf)))/((1-1/ge)*(1-3/ge)*(1-1/gf)*(1-3/gf))
    chk(f"(73)=(70)/(71) ge={ge} gf={gf} d={d}",abs(ratio/r73-1)<1e-11,ratio=ratio,r73=r73)
def ratio73(ge,gf,th):
    return (1-(ge+gf+3*th-3)/(ge*gf+th*(ge+gf)))/((1-Fr(1,1)/ge)*(1-Fr(3,1)/ge)*(1-Fr(1,1)/gf)*(1-Fr(3,1)/gf))
mx=-1e9; mn=1e9; arg=None; argmn=None; cnt=0
ges=[8,9,10,12,16,24,40,100,1000,10**5]
for ge in ges:
    for gf in ges:
        if gf<ge: continue
        t=Fr(1,ge)+Fr(1,gf)
        for d in [1,2,3,8,50,1000,10**6,10**9]:
            for th in sorted(set([Fr(1),Fr(d)]+[Fr(d*j,4) for j in (1,2,3)]+[Fr(1)+(Fr(d)-1)*Fr(j,7) for j in range(8)])):
                if th<1 or th>d: continue
                a0=Fr(ge+gf,1)+3*th; a0=a0/(ge*gf+th*(ge+gf))
                r=ratio73(ge,gf,th); dev=r-(1+4*t-a0); cnt+=1
                q=float(dev/(t*t))
                if q>mx: mx=q; arg=(ge,gf,d,float(th))
                if float(dev)<mn: mn=float(dev); argmn=(ge,gf,d,float(th))
print("grid points",cnt)
chk("(74) upper: max (ratio-(1+4t-a0))/t^2 <= 23",mx<=23,maxval=mx,at=arg)
chk("(74) lower: min ratio-(1+4t-a0) >= 0",mn>=0,minval=mn,at=argmn)
# sharper: is 23 attained? report; and lower bound failures
# limit g=8 flat
r=float(ratio73(8,8,Fr(10**12)))
chk("limit 2.7167346938 at ge=gf=8 flat d->inf",abs(r-2.7167346938)<1e-9,ratio=r)
# bound value at g=8,8: 23 t^2 = 1.4375
chk("23 t^2 at g=8,8 equals 1.4375",abs(23*(2/8)**2-1.4375)<1e-12,v=23*(2/8)**2)
# (74) at g=8,8 flat d->inf actual deviation
t=Fr(1,4); th=Fr(10**12); a0=(16+3*th)/(64+th*16)
print("   g=8,8 flat: ratio",r,"1+4t-a0",float(1+4*t-a0),"dev",r-float(1+4*t-a0),"dev/t^2",(r-float(1+4*t-a0))/float(t*t))
done()
