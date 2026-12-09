import numpy as np, sys
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
phi1=lambda x:(x-t1)*(x-t2)*(x-t3)
He4=lambda y:y**4-6*y**2+3; He5=lambda y:y**5-10*y**3+15*y
g=lambda y:He4(y)+He5(y)
def rmsnorm(h): return h/np.sqrt(np.mean(h*h))
def NS(X,K=5):
    a,b,c=3.4445,-4.7750,2.0315
    X=X/np.linalg.norm(X)
    for _ in range(K):
        A=X@X.T; X=a*X+b*A@X+c*A@A@X
    return X
def run(n,opt,seed,B,k=3,eta=0.5,d=4):
    rng=np.random.default_rng(seed)
    cr=np.random.default_rng(1000+seed%7)     # constants (inputs) vary with seed%7
    xis=cr.normal(size=(B,d)); xi=cr.normal(size=d); ys=cr.normal(size=B)+1.5
    U=rng.normal(size=(n,d))/np.sqrt(d)
    A=np.stack([phi1(rmsnorm(U@x)) for x in xis])          # train features a(xi_u)
    bt=g(rmsnorm(U@xi)); at=phi1(rmsnorm(U@xi))            # test b(xi), control a(xi)
    W0=rng.normal(size=(n,n))/np.sqrt(n); v=rng.normal(size=n)
    W=W0.copy(); hist=[]; M=np.zeros((n,n)); m=None; vv=None
    for t in range(k):
        f=(v@(W@A.T))/n; chi=f-ys
        G=np.einsum('u,i,uj->ij',chi,v,A)/n*n   # = sum_u chi_u v a_u^T  (entries Theta(1))
        if opt=='sgd': W=W-eta*G/n
        elif opt=='sign': W=W-eta*np.sign(G)/n
        elif opt=='adam':
            b1,b2=0.9,0.999; hist.append(G)
            T=len(hist); al=[(1-b1)*b1**(T-1-l)/(1-b1**T) for l in range(T)]; bl=[(1-b2)*b2**(T-1-l)/(1-b2**T) for l in range(T)]
            num=sum(a_*h for a_,h in zip(al,hist)); den=np.sqrt(sum(b_*h*h for b_,h in zip(bl,hist)))
            W=W-eta*np.where(den>0,num/np.where(den>0,den,1),0)/n
        elif opt=='lion':
            b1,b2=0.9,0.99
            if m is None: m=np.zeros_like(G)
            W=W-eta*np.sign(b1*m+(1-b1)*G)/n; m=b2*m+(1-b2)*G
        elif opt=='muon':
            M=0.9*M+G; W=W-eta*NS(M)          # ||update||_op ~ eta
    D=W-W0
    def rho(Amat,b):
        S=Amat@b; return np.sqrt(np.mean(S*S))/(n*np.sqrt(np.mean(Amat*Amat))*np.sqrt(np.mean(b*b)))
    return rho(D,bt),rho(D,at)
opt=sys.argv[1]; B=int(sys.argv[2])
for n in (250,1000,4000):
    r=np.array([run(n,opt,s,B) for s in range(6 if n<4000 else 3)])
    print(f"{opt} B={B} n={n:5d}  rho(dW.b) mean {r[:,0].mean():.4f} (sqrt(n)*: {np.sqrt(n)*r[:,0].mean():.3f})   control rho(dW.a) mean {r[:,1].mean():.4f}")
