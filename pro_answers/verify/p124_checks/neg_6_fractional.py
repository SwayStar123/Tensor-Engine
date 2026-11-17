import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
from scipy.optimize import linprog
rng=np.random.default_rng(7)
def bracket(mu,s,L=4,tmax=60.0):
    # y scaled by mu1; unknown c_0..c_L ; constraints on grid of x
    sc=mu[1]; m=np.array([mu[j]/sc**j for j in range(L+1)])
    t=np.unique(np.concatenate([np.linspace(0,tmax,12001),np.geomspace(1e-4,60,3000)]))
    x=t**2   # x=t^2, x^s = t^(2s)
    A=np.vander(x,L+1,increasing=True); tgt=x**s
    res={}
    # upper
    bnds=[(None,None)]*L+[(0,None)]
    r=linprog(m,A_ub=-A,b_ub=-tgt,bounds=bnds,method="highs"); cu=r.x; assert r.status==0,r.message
    bnds=[(None,None)]*L+[(None,0)]
    r2=linprog(-m,A_ub=A,b_ub=tgt,bounds=bnds,method="highs"); cl=r2.x; assert r2.status==0,r2.message
    # verify on a much finer grid incl. asymptotics
    tt=np.unique(np.concatenate([np.linspace(0,60,400_001),np.geomspace(1e-8,1e5,200000)])); xx=tt**2
    Av=np.vander(xx,L+1,increasing=True)
    gu=(Av@cu-xx**s).min(); gl=(xx**s-Av@cl).min()
    # relative violation; apply shift to guarantee
    return cl,cu,m,sc,gl,gu
def mu_flat(d,e,f,L=4):
    tr=[None]+[float(d)]*8
    return [1.0]+[product_moment(k,e-d,f-d,d,e,f,tr) for k in range(1,L+1)]
def mc_half(m,n,K,nd,d,e,f,s,batch=10000):
    v=[]
    for _ in range(nd//batch):
        G=rng.standard_normal((batch,m,K))@rng.standard_normal((batch,K,n))
        sv=np.linalg.svd(G,compute_uv=False)[:,:d]**2/(e*f); v.append((sv**-s).mean(1))
    v=np.concatenate(v); return v.mean(),v.std()/np.sqrt(len(v))
for (d,e,f) in [(12,20,20),(12,24,24),(10,20,22)]:
    ge,gf=e-d,f-d
    for s in (0.5,0.25):
        mu=mu_flat(d,e,f)
        cl,cu,m,sc,gl,gu=bracket(mu,s)
        # shift constants to make strictly valid (tiny)
        cu2=cu.copy(); cu2[0]+=max(0,-gu)+1e-12; cl2=cl.copy(); cl2[0]-=max(0,-gl)+1e-12
        lo=(cl2@m)*sc**s; hi=(cu2@m)*sc**s
        mcv,se=mc_half(e,f,d,60000,d,e,f,s)
        width=(hi-lo)/mcv
        tt=np.unique(np.concatenate([np.linspace(0,60,400_001),np.geomspace(1e-8,1e5,200000)])); xx=tt**2; Av=np.vander(xx,5,increasing=True)
        sl=(xx**s-Av@cl2).min(); sh=(Av@cu2-xx**s).min()
        chk(f"(80) s={s} shape(e,f,d)=({e},{f},{d}) g=({ge},{gf}): P_- <= y^s <= P_+ on fine grid after 1e-12 shift (LP grid slack before: {gl:.2e},{gu:.2e})",sl>=0 and sh>=0 and cu2[4]>=0 and cl2[4]<=0,min_slack_lo=sl,min_slack_hi=sh)
        chk(f"(80) s={s} ({e},{f},{d}) bracket contains MC value",lo-4*se<=mcv<=hi+4*se,lo=lo,mc=mcv,se=se,hi=hi)
        chk(f"(80) s={s} ({e},{f},{d}) bracket informative (width<10% of MC)",width<0.10,rel_width=width,half_width_rel=width/2)
        print("   coeffs hi",cu2,"lo",cl2,"mu",np.array(mu)[:5])
# control: moments perturbed by the wrong gap must break containment
d,e,f=12,20,20; mu=mu_flat(d,e,f)
mu_w=mu_flat(d,e+3,f+3); cl,cu,m,sc,gl,gu=bracket(mu_w,0.5); lo=(cl@m)*sc**0.5; hi=(cu@m)*sc**0.5
mcv,se=mc_half(e,f,d,60000,d,e,f,0.5)
print("   control bracket from wrong moments: lo,hi",lo,hi,"mc",mcv)
chk("control: bracket from wrong moments excludes the true MC value",not(lo<=mcv<=hi))
done()
