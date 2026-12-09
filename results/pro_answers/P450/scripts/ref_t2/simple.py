import numpy as np
from scipy import integrate
from scipy.stats import norm
q=lambda x: np.sign(x-1.0); He3=lambda y:y**3-3*y
zs,ws=np.polynomial.hermite_e.hermegauss(100); ws=ws/np.sqrt(2*np.pi)
def E(fun,c):
    inner=lambda x: np.sum(ws*fun(x,c*x+np.sqrt(1-c*c)*zs))*norm.pdf(x)
    return sum(integrate.quad(inner,a,b,limit=200,epsabs=1e-13)[0] for a,b in ((-np.inf,1),(1,np.inf)))
for c in (-0.6,-0.2,0.3,0.7,0.95):
    print(c, "E[F]=%.1e  E[F^3]=%.4f  E[F^2]=%.3f"%(E(lambda x,y:q(x)*He3(y),c),E(lambda x,y:q(x)*He3(y)**3,c),E(lambda x,y:He3(y)**2,c)))
print("q modes:",[round(E(lambda x,y:q(x)*np.polynomial.hermite_e.hermeval(x,[0]*m+[1]),0.0),5) for m in range(6)])
# finite n check with RMSNorm
r=np.random.default_rng(0)
for n in (1000,10000,100000):
    vals=[]
    for _ in range(200):
        X=r.normal(size=n); Y=0.7*X+np.sqrt(1-.49)*r.normal(size=n)
        x=X/np.sqrt(np.mean(X*X)); y=Y/np.sqrt(np.mean(Y*Y))
        vals.append(np.mean(q(x)*He3(y)))
    print(n,"mean T %.4f  sqrt(n) sd %.2f"%(np.mean(vals),np.sqrt(n)*np.std(vals)))
