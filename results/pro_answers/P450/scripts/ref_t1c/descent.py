# Descent identity check (C7/Prop 3.2), B=1, sign descent on W (lr t/n) and R (lr t): (f_{k-1}-f_0)/t vs -(k-1) sign(chi) sum E|grad f|
import numpy as np
def run(n,t,k,seed):
    rng=np.random.default_rng(seed)
    x1=np.maximum(rng.standard_normal(n),0); W=rng.standard_normal((n,n))/np.sqrt(n); R=rng.standard_normal(n)
    f0=None
    for step in range(1,k):
        h=W@x1; x2=np.maximum(h,0); f=R@x2/n; chi=f-1.0
        if f0 is None: f0=f
        W=W-(t/n)*np.sign(np.outer((h>0)*R*chi,x1)); R=R-t*np.sign(chi*x2)
    h=W@x1; f=R@np.maximum(h,0)/n
    return (f-f0)/t
pred=lambda k: (k-1)*(np.sqrt(2/np.pi)*0.5*(1/np.sqrt(2*np.pi)) + np.sqrt(0.5)/np.sqrt(2*np.pi))
for k in (2,3):
    print(k,"pred",pred(k),[round(run(3000,0.01,k,s),4) for s in range(3)])
