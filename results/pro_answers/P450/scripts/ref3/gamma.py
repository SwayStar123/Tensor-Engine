# first layer, d=2, symmetric data, odd phi, no bias: mu=0 exactly. Is P*||xbar||^2/n -> Vbar (1+o(1))?
import numpy as np
r=np.random.default_rng(0); d=2
for n,P in [(1000,1000),(4000,4000)]:
    vals=[]
    for s in range(20):
        U=r.standard_normal((n,d)); Xi=r.standard_normal((P,d))
        X=np.tanh(Xi@U.T)          # P x n features
        xbar=X.mean(0); Vbar=(X**2).mean()
        vals.append(P*(xbar@xbar)/n/Vbar)
    vals=np.array(vals); print(n,P,'P|xbar|^2/(n Vbar): mean %.3f sd %.3f min %.3f max %.3f'%(vals.mean(),vals.std(),vals.min(),vals.max()))
