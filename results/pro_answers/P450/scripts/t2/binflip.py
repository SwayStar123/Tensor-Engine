import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
q=lambda x:np.sign((x-t1)*(x-t2)*(x-t3))
g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
rng=np.random.default_rng(3)
for c in (0.0,0.5):
  for n in (2000,20000):
    A=[];B=[]
    for _ in range(1000):
        X=rng.normal(size=n); Y=c*X+np.sqrt(1-c*c)*rng.normal(size=n)
        x=X/np.sqrt(np.mean(X*X)); y=Y/np.sqrt(np.mean(Y*Y))
        T=np.mean(q(x)*g(y)); Tf=np.mean(q(-x)*g(-y)); A.append(T); B.append(T+Tf)
    print(f"binary c={c} n={n}: mean T={np.mean(A):+.4f}  n*Var(T)={n*np.var(A):.1f}  n*Var(T+T∘flip)={n*np.var(B):.1f}")
