import math, numpy as np, torch
from scipy import integrate
K=50304; P=32
w=1/np.arange(1,K+1); pi=w/w.sum()
print("Zipf tokens P(held id in 8192 step pos):", (pi*(1-(1-pi)**8192)).sum(), " uniform:", 1-(1-1/K)**8192)
# P(event) B=1 by MC-free exact: 1 - E[(1-d/K)^32]
rng=np.random.default_rng(0)
# MC check of P(event) and clean single
M=2_000_000; ev=0; clean=0
for _ in range(20):
    s=rng.integers(0,K,(M//20,P)); h=rng.integers(0,K,(M//20,P))
    allids=np.concatenate([s,h],1); allids.sort(1)
    ndist=(np.diff(allids,1)!=0).sum(1)+1
    # event: any held id in step
    ss=np.sort(s,1)
    e=np.array([np.isin(h[i],ss[i]).any() for i in range(len(s))]) if False else None
    # vectorized: event iff distinct(all) < distinct(s)+distinct(h)
    ds=(np.diff(ss,1)!=0).sum(1)+1; hs=np.sort(h,1); dh=(np.diff(hs,1)!=0).sum(1)+1
    evv=ndist<ds+dh
    ev+=evv.sum(); clean+=((ndist==63)&evv).sum()
print("MC P(event)",ev/M,"P(clean single 63 distinct)",clean/M,"ratio",clean/ev)
# h(e)
def h_q(e):
    phi=lambda z: math.exp(-z*z/2)/math.sqrt(2*math.pi)
    return math.sqrt(2/math.pi)-2*e*integrate.quad(lambda z: z*phi(z)/(z+e),0,math.inf,epsabs=1e-14,epsrel=1e-12)[0]
def h_direct(e):
    phi=lambda z: math.exp(-z*z/2)/math.sqrt(2*math.pi)
    f=lambda z: phi(z)*e/(z+e)**2
    return 2*(integrate.quad(f,0,10*e+1e-300,limit=500,epsabs=0,epsrel=1e-12)[0]+integrate.quad(f,10*e,math.inf,limit=500,epsabs=0,epsrel=1e-12)[0])
for e in [0,1e-6,1e-3,0.1,1,10]:
    print("h",e,h_q(e), h_direct(e) if e>0 else math.sqrt(2/math.pi))
# Stein + Adam first step with bias correction, torch.optim.Adam on a scalar quadratic-free: update for gradient g
g=torch.tensor([3e-9,-2e-8,5.0,-1e-9]); p=torch.zeros(4,requires_grad=True)
opt=torch.optim.Adam([p],lr=1.0,eps=1e-8); p.grad=g.clone(); opt.step()
print("torch Adam step", p.detach().tolist(), "psi", (-g/(g.abs()+1e-8)).tolist())
# Stein MC: (d,G) jointly gaussian, E[d psi(G)] vs Cov * h(e)/s
gen=np.random.default_rng(1)
for e in [0.0,0.3,2.0]:
    s=1.7; eps=e*s; c=0.6
    n=4_000_000; z1=gen.standard_normal(n); z2=gen.standard_normal(n)
    G=s*z1; d=(c/s)*z1+0.9*z2
    psi=G/(np.abs(G)+eps)
    est=(d*psi).mean(); se=(d*psi).std()/math.sqrt(n)
    print("Stein e",e,"MC",est,"+-",se,"formula",c*h_q(e)/s)
