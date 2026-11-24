import numpy as np
b1,b2=0.9,0.95
# Adam per-coordinate |m_hat/sqrt(v_hat)| sup over gradient histories, bias-corrected, at step t (Cauchy-Schwarz, tight)
cs=[]
for t in range(1,200):
    k=np.arange(t)
    c=(1-b1)/(1-b1**t)*np.sqrt((1-b2**t)/(1-b2))*np.sqrt(((b1**2/b2)**k).sum())
    cs.append(c)
cs=np.array(cs); print("c_A(t) t=1..12:",np.round(cs[:12],4)," max",cs.max(),"at t",cs.argmax()+1, " limit",cs[-1])
# total displacement bound: sum_t c_A(t)*sched_t vs 1.165*Lambda
def sched(t,T=512,warm=None):
    w=round(0.02*T) if warm is None else warm
    if t<w: return (t+1)/w
    pr=(t-w)/(T-w); return 0.1+0.9*0.5*(1+np.cos(np.pi*pr))
print("warmup steps", round(0.02*512))
pi2=0.007731721378934298
def bound(t,base,s0=pi2,cA=None,wd=0.1):
    lam=sum(sched(k) for k in range(t))
    disp=sum((cs[k] if cA is None else cA)*sched(k) for k in range(t))
    decay=np.prod([1-base*sched(k)*wd for k in range(t)])
    a=base*disp/decay
    if a>=1: return lam,a,np.inf
    return lam,a,((np.sqrt(s0)+2*a)*(1+a)/(1-a))**2
for base in (2**-7,2**-8,2**-9):
    print("base 2^%d"%round(np.log2(base)))
    for t in (4,8,12,13,14,16,20,21,24,32,40,60):
        lam,a,s=bound(t,base,cA=1.165,wd=0)
        lam2,a2,s2=bound(t,base)
        print(f"  t={t:3d} Lam={lam:6.2f} a={a:.4f} s<={s:.4f} | exact cA(t)+wd: a={a2:.4f} s<={s2:.4f}")
    for thr in (0.0297,0.0357,0.071):
        tt=next(t for t in range(1,400) if bound(t,base)[2]>=thr); print("   first t with bound >= %.4f: %d"%(thr,tt))
# collapse threshold for a token-blind MEAN cotangent with a uniform off-diagonal kappa
SP="<scratch>"
p=np.load(SP+"/work/DATA/unigram.npy").astype(np.float64); p/=p.sum()
pi3=(p**3).sum()
for kap in np.linspace(0,0.06,13):
    R=((p*(p+kap)**2).sum())/(pi2+kap)
    print(f"kappa {kap:.3f} s={pi2+kap:.4f} P=1/R={1/R:6.2f} h={np.pi/2/R-1:6.1f}")
# white cotangent: R = sum p (Kp)_u^2 ... for white cotangent R=sum_u p_u^2 K... : R = sum_uv p_u p_v K_uv^2
for kap in (0.03,0.05,0.06,0.0634,0.07):
    R=pi2+(1-pi2)*kap**2   # p^T K∘K p with uniform off-diag kappa
    print(f"white: kappa {kap:.4f} s={pi2+(1-pi2)*kap:.4f} P={1/R:.1f} h={np.pi/2/R-1:.1f}")
