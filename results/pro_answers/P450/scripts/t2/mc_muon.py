import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
phi1=lambda x:(x-t1)*(x-t2)*(x-t3)
g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
rms=lambda h:h/np.sqrt(np.mean(h*h))
a_,b_,c_=3.4445,-4.7750,2.0315
s=1.0
for _ in range(5): s=a_*s+b_*s**3+c_*s**5
def run(n,seed,B=2,k=3,eta=0.5,d=4,full=False):
    rng=np.random.default_rng(seed); cr=np.random.default_rng(1000+seed%7)
    xis=cr.normal(size=(B,d)); xi=cr.normal(size=d); ys=cr.normal(size=B)+1.5
    U=rng.normal(size=(n,d))/np.sqrt(d)
    A=np.stack([phi1(rms(U@x)) for x in xis]); bt=g(rms(U@xi)); at=phi1(rms(U@xi))
    v=rng.normal(size=n)
    # forward needs W0 a_u only: W0 is Gaussian; W0@A.T has iid-like rows -> sample exactly via W0
    if full:
        W0=rng.normal(size=(n,n))/np.sqrt(n); W0A=W0@A.T
    else:
        # exact law of (W0 a_1, W0 a_2): Gaussian rows with covariance A A^T / n
        L=np.linalg.cholesky(A@A.T/n); W0A=rng.normal(size=(n,B))@L.T
    m=np.zeros(n); D_left=v/np.linalg.norm(v); w_sum=np.zeros(n)  # Delta W = -eta*s* vhat (sum_t mhat_t)^T
    for t in range(k):
        f=(v@(W0A - eta*s*np.outer(D_left, 0)[:, :B] ))/n if False else None
        WA = W0A - eta*s*np.outer(D_left, A@w_sum)          # (W0+DeltaW) a_u
        f=(v@WA)/n; chi=f-ys
        m=0.9*m+ (chi@A)            # momentum row factor (left factor v fixed)
        w_sum+= m/np.linalg.norm(m)
    S=D_left*(w_sum@bt); Sc=D_left*(w_sum@at)
    Dnorm=np.linalg.norm(w_sum)     # ||Delta W||_F/(eta*s)
    rho=lambda S,b: np.sqrt(np.mean(S*S))/(n*(Dnorm/n)*np.sqrt(np.mean(b*b)))
    return rho(S,bt),rho(Sc,at)
for n in (1000,8000,64000):
    r=np.array([run(n,s) for s in range(40)])
    print(f"muon(rank-1 exact) n={n:6d} rho(dW.b) mean {r[:,0].mean():.4f} sqrt(n)*: {np.sqrt(n)*r[:,0].mean():.2f}  control {r[:,1].mean():.3f}")
print("--- medians, 200 seeds ---")
for n in (1000,8000,64000):
    r=np.array([run(n,s) for s in range(200)])
    print(f"n={n:6d} median sqrt(n)*rho(dW.b) {np.sqrt(n)*np.median(r[:,0]):.2f}  mean {np.sqrt(n)*r[:,0].mean():.2f}  control median {np.median(r[:,1]):.3f}")
