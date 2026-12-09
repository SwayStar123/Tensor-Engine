# independent: A1, A0 by scipy quad; limit m2 by 2D Gauss-Hermite; finite-n network
import numpy as np
from scipy.integrate import quad
from numpy.polynomial.hermite_e import hermegauss
sig=lambda z:1/(1+np.exp(-z)); psi=lambda z:z*sig(z); dpsi=lambda z:sig(z)+z*sig(z)*(1-sig(z))
gs=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
A1=quad(lambda x:x*dpsi(x)**2*gs(x),-30,30)[0]/2; A0=quad(lambda x:x*psi(x)**2*gs(x),-30,30)[0]/2
A1b=quad(lambda x:x*(dpsi(x)-.5)*gs(x),-30,30)[0]/2; A0b=quad(lambda x:x**3*(2*sig(x)-1)*gs(x),-30,30)[0]/4
print('A1',A1,A1b,'A0',A0,A0b,'M',A1+A0)
x,w=hermegauss(160); w=w/w.sum(); G=x[:,None]; V=x[None,:]; W=w[:,None]*w[None,:]
E=lambda A:(A*W).sum()
def lim(t,K=2):
    h=G+0*V; v=V+0*G; ms=[]
    for k in range(K):
        ms.append(E(h)); chi=E(v*psi(h))-1
        h,v=h-t*chi*dpsi(h)*v, v-t*chi*psi(h)
    ms.append(E(h)); return ms
for t in [0.4,0.1,0.05,0.025]: print('t',t,'m/t^2',[round(m/t**2,5) for m in lim(t,3)])
def net(n,t,seed):
    r=np.random.default_rng(seed); x=np.tanh(r.standard_normal(n)); x/=np.sqrt(x@x/n)
    Wm=r.standard_normal((n,n))/np.sqrt(n); v=r.standard_normal(n); ms=[]
    for k in range(3):
        h=Wm@x; ms.append(h.mean()); chi=v@psi(h)/n-1
        Wm-=t*chi*np.outer(v*dpsi(h),x)/n; v=v-t*chi*psi(h)
    return ms
for n,S in [(2000,12),(8000,8)]:
    R=np.array([net(n,0.4,1000+s) for s in range(S)])
    print(n,'m1 %.4f+-%.4f'%(R[:,1].mean(),R[:,1].std()),'m2 %.4f+-%.4f (se %.4f)'%(R[:,2].mean(),R[:,2].std(),R[:,2].std()/np.sqrt(S)))
