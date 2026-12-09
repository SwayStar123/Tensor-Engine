import numpy as np
from scipy import integrate
from scipy.stats import norm
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
q=lambda x: np.sign((x-t1)*(x-t2)*(x-t3))
g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
def E(fun,c):
    # E[fun(X,Y)], Y=cX+sqrt(1-c^2)Z ; integrate Z exactly by Gauss-Hermite, X by adaptive quad piecewise
    zs,ws=np.polynomial.hermite_e.hermegauss(80); ws=ws/np.sqrt(2*np.pi)
    inner=lambda x: np.sum(ws*fun(x,c*x+np.sqrt(1-c*c)*zs))*norm.pdf(x)
    pts=[-np.inf,t1,t2,t3,np.inf]; tot=0
    for a,b in zip(pts[:-1],pts[1:]):
        tot+=integrate.quad(inner,a,b,limit=200,epsabs=1e-12,epsrel=1e-12)[0]
    return tot
for c in (-0.5,0.0,0.5,0.9):
    print(f"c={c}: E[q(X)g(Y)]={E(lambda x,y:q(x)*g(y),c):+.2e}   E[(q g)^3]={E(lambda x,y:q(x)*g(y)**3,c):+.4e}")
