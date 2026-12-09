import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
q=lambda x: np.sign((x-t1)*(x-t2)*(x-t3))
g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
def rmsn(x): return x/np.sqrt(np.mean(x**2))
def ns(X,K=5):
    a,b,c=3.4445,-4.7750,2.0315
    X=X/np.linalg.norm(X)
    for _ in range(K):
        A=X@X.T; X=a*X+b*A@X+c*A@A@X
    return X
def run(n,opt,seed,k=3,eta=0.5,y=1.0,d=4):
    r=np.random.default_rng(seed)
    U=r.normal(size=(n,d))*0.7; xu=r.normal(size=d); xi=r.normal(size=d)
    a=q(rmsn(U@xu)); b=g(rmsn(U@xi))
    W0=r.normal(size=(n,n))/np.sqrt(n); v=r.normal(size=n); W=W0.copy()
    m=np.zeros((n,n)); s=np.zeros((n,n)); b1,b2=0.9,0.999
    for t in range(1,k+1):
        f=v@W@a/n; chi=f-y
        G=chi*np.outer(v,a)/n
        if opt=='sgd': W-=eta*n*G
        elif opt=='sign': W-=eta/n*np.sign(G)
        elif opt=='adam':
            m=b1*m+(1-b1)*G; s=b2*s+(1-b2)*G**2
            mh=m/(1-b1**t); sh=s/(1-b2**t)
            eps=0.3*np.sqrt(np.mean(G**2))  # relative eps
            W-=eta/n*mh/(np.sqrt(sh)+eps)
        elif opt=='lion':
            upd=np.sign(b1*m+(1-b1)*G); m=0.99*m+0.01*G; W-=eta/n*upd
        elif opt=='muon':
            m=0.9*m+G; W-=eta*ns(m)
    D=W-W0
    sv=np.linalg.svd(D,compute_uv=False)
    S=D@b
    rho=np.sqrt(np.mean(S**2))/(n*np.sqrt(np.mean(D**2))*np.sqrt(np.mean(b**2)))
    Sa=D@q(rmsn(U@xi))
    rhoa=np.sqrt(np.mean(Sa**2))/(n*np.sqrt(np.mean(D**2)))
    return rho,rhoa,sv[1]/sv[0]
for opt in ['sgd','sign','adam','lion','muon']:
    for n in [250,1000,3000]:
        R=np.array([run(n,opt,s) for s in range(6)])
        print(opt,n,"rho %.4f  sqrt(n)rho %.3f  control %.3f  sv2/sv1 %.1e"%(R[:,0].mean(),np.sqrt(n)*R[:,0].mean(),R[:,1].mean(),R[:,2].max()))
