import numpy as np
from numpy.polynomial.hermite_e import hermeval
from scipy.optimize import fsolve
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
He=lambda m,t: hermeval(t,[0]*m+[1])
def qm(ts,m):
    t1,t2,t3=ts
    if m==0:
        from scipy.stats import norm
        P=lambda a,b: norm.cdf(b)-norm.cdf(a)
        return (-P(-np.inf,t1)+P(t1,t2)-P(t2,t3)+P(t3,np.inf))
    return 2*(phi(t1)*He(m-1,t1)-phi(t2)*He(m-1,t2)+phi(t3)*He(m-1,t3))
best=[]
for m in (4,):
  for t3 in [0.5,1.0,1.5,2.0,2.5]:
    for a in np.linspace(-3,3,25):
      for b in np.linspace(-3,3,25):
        if not a<b<t3: continue
        s,info,ier,msg=fsolve(lambda t:[qm([t[0],t[1],t3],m),qm([t[0],t[1],t3],m+1)],[a,b],full_output=True,xtol=1e-15)
        ts=[s[0],s[1],t3]
        if ier==1 and s[0]<s[1]-1e-3<t3 and max(abs(qm(ts,m)),abs(qm(ts,m+1)))<1e-14 and min(abs(np.diff(ts)))>1e-3 and abs(s[0])<6:
          best.append(tuple(np.round(ts,12)))
for t in sorted(set(best)): 
    print(t, ["%.3e"%qm(t,k) for k in range(0,8)])
