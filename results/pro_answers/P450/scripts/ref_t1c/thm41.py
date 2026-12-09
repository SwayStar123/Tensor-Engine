# Independent check of the Thm 4.1 P=1 correction: relu features, B=1, sign / Adam, rho per Sec 2.3 (rms over ALL entries)
import numpy as np
from scipy.stats import multivariate_normal
from scipy import integrate
c=0.3
# exact: E[1[X>0] Y+] for corr c, standard
f=lambda y,x: y*np.exp(-(x*x-2*c*x*y+y*y)/(2*(1-c*c)))/(2*np.pi*np.sqrt(1-c*c))
E,_=integrate.dblquad(f,0,np.inf,0,np.inf)
print("E[1[X>0]Y+] =",E," (1+c)/(2sqrt(2pi)) =",(1+c)/(2*np.sqrt(2*np.pi)))
pred_corr=E/(np.sqrt(0.5)*np.sqrt(0.5)); pred_given=E/np.sqrt(0.5)
print("corrected",pred_corr," given",pred_given)
rms=lambda a: np.sqrt(np.mean(a*a))
def run(n,opt,t,k,seed):
    rng=np.random.default_rng(seed)
    xu=np.array([1.,0.]); xi=np.array([c,np.sqrt(1-c*c)])
    U=rng.standard_normal((n,2)); W0=rng.standard_normal((n,n))/np.sqrt(n); W=W0.copy(); R=rng.standard_normal(n)
    hu=U@xu; h=U@xi; x1u=np.maximum(hu,0); x1=np.maximum(h,0)
    m={};v={}
    for step in range(1,k):
        h2=W@x1u; x2=np.maximum(h2,0); chi=R@x2/n-1.0
        gW=np.outer((h2>0)*R*chi/n,x1u); gR=chi*x2/n
        for nm,g,lr in (("W",gW,t/n),("R",gR,t)):
            if opt=="sign": u=np.sign(g)
            else:
                b1,b2=0.9,0.999
                m[nm]=b1*m.get(nm,0*g)+(1-b1)*g; v[nm]=b2*v.get(nm,0*g)+(1-b2)*g*g
                u=(m[nm]/(1-b1**step))/(np.sqrt(v[nm]/(1-b2**step))+1e-30)
            if nm=="W": W=W-lr*u
            else: R=R-lr*u
    D=W-W0; S=D@x1
    return rms(S)/(n*rms(D)*rms(x1))
for n in (1000,4000):
    for opt,k in (("sign",2),("adam",3)):
        vals=[run(n,opt,0.02,k,s) for s in range(3)]
        print(n,opt,k,np.round(vals,4))
