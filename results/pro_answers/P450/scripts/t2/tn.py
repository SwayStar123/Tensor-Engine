import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
phi1=lambda x:(x-t1)*(x-t2)*(x-t3)
g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
rng=np.random.default_rng(5)
for c in (0.0,0.5,0.9):
  for n in (1000,8000,64000,512000):
    r=[]
    for _ in range(400 if n<100000 else 100):
        X=rng.normal(size=n); Y=c*X+np.sqrt(1-c*c)*rng.normal(size=n)
        x=X/np.sqrt(np.mean(X*X)); y=Y/np.sqrt(np.mean(Y*Y))
        a=phi1(x); b=g(y); r.append(np.sqrt(n)*abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    print(f"c={c} n={n:7d} median sqrt(n)|cos(a,b)| = {np.median(r):.3f}   mean {np.mean(r):.3f}")
