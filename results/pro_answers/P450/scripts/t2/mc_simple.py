import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
q=lambda x:np.sign(x-1.0)
g=lambda y:y**3-3*y
rms=lambda h:h/np.sqrt(np.mean(h*h))
def run(n,opt,seed,k=3,eta=0.5,d=4,eps_rel=0.3):
    rng=np.random.default_rng(seed); cr=np.random.default_rng(1000+seed%7)
    xu=cr.normal(size=d); xi=cr.normal(size=d); y=cr.normal()+1.5
    U=rng.normal(size=(n,d))/np.sqrt(d)
    a=q(rms(U@xu)); bt=g(rms(U@xi)); at=q(rms(U@xi))
    W0=rng.normal(size=(n,n))/np.sqrt(n); v=rng.normal(size=n); W=W0.copy(); hist=[]
    for t in range(k):
        f=v@(W@a)/n; chi=f-y
        G=chi*np.outer(v,a)                        # Theta(1) entries
        if opt=='sgd': W=W-eta*G/n
        elif opt=='sign': W=W-eta*np.sign(G)/n
        else:  # bias-corrected Adam, eps fixed relative to the Theta(1) gradient entries
            b1,b2=0.9,0.999; hist.append(G); T=len(hist)
            al=[(1-b1)*b1**(T-1-l)/(1-b1**T) for l in range(T)]; bl=[(1-b2)*b2**(T-1-l)/(1-b2**T) for l in range(T)]
            W=W-eta*(sum(x*h for x,h in zip(al,hist))/(np.sqrt(sum(x*h*h for x,h in zip(bl,hist)))+eps_rel))/n
    D=W-W0
    r=lambda A,b: np.sqrt(np.mean((A@b)**2))/(n*np.sqrt(np.mean(A*A))*np.sqrt(np.mean(b*b)))
    return r(D,bt),r(D,at)
for opt in ('sgd','adam_eps0.3','sign'):
  for n in (250,1000,4000):
    R=np.array([run(n,opt,s) for s in range(6 if n<4000 else 3)])
    print(f"{opt:12s} n={n:5d} rho(dW.b)={R[:,0].mean():.4f} (sqrt(n)*{np.sqrt(n)*R[:,0].mean():.2f})  control rho(dW.a)={R[:,1].mean():.3f}")
