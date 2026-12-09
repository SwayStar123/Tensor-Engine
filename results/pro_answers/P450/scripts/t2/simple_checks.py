import numpy as np
q=lambda x: np.sign(x-1.0); He3=lambda y:y**3-3*y
r=np.random.default_rng(0)
# radial projection test at fixed c: E[F | R] where R = |whitened (X,Y)|; test E[F*(R^2-2)] and E[F*(R^4-8)]
for c in (0.5,-0.5):
    z1=r.normal(size=8_000_000); z2=r.normal(size=8_000_000)
    X=z1; Y=c*z1+np.sqrt(1-c*c)*z2; R2=z1**2+z2**2; F=q(X)*He3(Y)
    se=lambda v: v.std()/np.sqrt(v.size)
    print(f"c={c}: E[F]={F.mean():+.4f}±{se(F):.4f}  E[F(R²-2)]={np.mean(F*(R2-2)):+.3f}±{se(F*(R2-2)):.3f}  E[F(R⁴-8)]={np.mean(F*(R2**2-8)):+.2f}±{se(F*(R2**2-8)):.2f}")
# finite-n: U-flip and per-row flip
for c in (0.5,):
  for n in (2000,20000):
    A=[];B=[];C=[]
    for _ in range(800):
        Xr=r.normal(size=n); Yr=c*Xr+np.sqrt(1-c*c)*r.normal(size=n)
        x=Xr/np.sqrt(np.mean(Xr**2)); y=Yr/np.sqrt(np.mean(Yr**2))
        T=np.mean(q(x)*He3(y)); Tf=np.mean(q(-x)*He3(-y))
        s=np.where(np.arange(n)%2==0,1,-1)   # per-row flip pattern (half the rows of U)
        Ts=np.mean(q(s*x)*He3(s*y))
        A.append(T);B.append(T+Tf);C.append(T+Ts)
    print(f"c={c} n={n}: n Var T={n*np.var(A):.1f}  n Var(T+T∘Uflip)={n*np.var(B):.1f}  n Var(T+T∘rowflip_half)={n*np.var(C):.1f}")
