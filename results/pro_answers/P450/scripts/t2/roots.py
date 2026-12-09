import numpy as np
from numpy.polynomial.hermite_e import hermeval
from scipy.optimize import fsolve
print("roots of 558c^3+441c^2+351c+58:", np.roots([558,441,351,58]))
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
He=lambda m,t: hermeval(t,[0]*m+[1])
# q = sign((x-t1)(x-t2)): E[q He_m] = -2phi(t1)He_{m-1}(t1)+2phi(t2)He_{m-1}(t2) (m>=1)
def eqs(t,m):
    t1,t2=t
    return [phi(t2)*He(m-1,t2)-phi(t1)*He(m-1,t1), phi(t2)*He(m,t2)-phi(t1)*He(m,t1)]
sols=set()
for m in range(3,8):
  for a in np.linspace(-4,4,41):
    for b in np.linspace(-4,4,41):
      if b<=a+0.05: continue
      s,info,ier,msg=fsolve(eqs,[a,b],args=(m,),full_output=True,xtol=1e-14)
      if ier==1 and s[1]-s[0]>1e-3 and abs(s[0]+s[1])>1e-3 and max(abs(np.array(eqs(s,m))))<1e-13:
        sols.add((m,round(s[0],10),round(s[1],10)))
for s in sorted(sols): print(s)
