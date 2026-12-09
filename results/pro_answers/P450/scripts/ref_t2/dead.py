import numpy as np
exec(open('cxt.py').read().split("def run")[0])
n=500; r=np.random.default_rng(1); d=4
U=r.normal(size=(n,d))*0.7; xu=r.normal(size=d)
a=q(rmsn(U@xu)); W0=r.normal(size=(n,n))/np.sqrt(n); v=r.normal(size=n)
for eta in (0.5,3.0):
  for k in (2,3):
    W=W0.copy(); signs=[]
    for t in range(k):
        chi=v@W@a/n-1.0; signs.append(np.sign(chi)); W-=eta/n*np.sign(chi*np.outer(v,a)/n)
    print("eta",eta,"k",k,"sign(chi_t)",signs,"max|dW|",np.abs(W-W0).max())
