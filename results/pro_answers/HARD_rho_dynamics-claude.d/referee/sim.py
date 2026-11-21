import numpy as np, sys
def sim(n,L,c,eta1,eta2,s1=1.2,s2=1.3,q0=1.0,seed=0,zero_w2=False):
    g=np.random.default_rng(seed)
    h1=g.normal(0,np.sqrt(q0),n); r=g.normal(0,1,n)
    W1=[g.normal(0,s1/np.sqrt(n),(n,n)) for _ in range(L)]
    W2=[g.normal(0,s2/np.sqrt(n),(n,n)) for _ in range(L)]
    def fwd(W1,W2):
        h=h1.copy(); cache=[]; U=[]
        for l in range(L):
            s=np.sqrt((h**2).mean()); v=h/s; z=W1[l]@v; a=np.maximum(z,0); gl=W2[l]@a
            cache.append((s,v,z,a)); U.append(c*gl); h=h+c*gl
        return h,cache,U
    h,cache,U0=fwd(W1,W2)
    s=np.sqrt((h**2).mean()); v=h/s
    d=(r-v*(v@r)/n)/s/n      # df/dh_{L+1}
    N1=[None]*L; N2=[None]*L
    for l in reversed(range(L)):
        sl,vl,z,a=cache[l]
        dg=c*d
        G2=np.sign(dg)[:,None]*np.sign(a)[None,:]
        dz=(z>0)*(W2[l].T@dg)
        G1=np.sign(dz)[:,None]*np.sign(vl)[None,:]
        dv=W1[l].T@dz
        d=d+(dv-vl*(vl@dv)/n)/sl
        N1[l]=W1[l]-eta1/n*G1; N2[l]=W2[l]-eta2/n*G2
    _,_,U=fwd(N1,N2)
    U=np.array(U); G=U@U.T/n
    D=np.trace(G); Q=G.sum()
    return (Q/D-1)/(L-1), (Q-D)/c**2, D/c**2
def limit(L,c,eta1,eta2,s1=1.2,s2=1.3,q0=1.0,R=1.0,M=2_000_000,seed=1):
    g=np.random.default_rng(seed)
    gam2=s1**2*s2**2/2
    q=[q0+l*c*c*gam2 for l in range(L+1)]   # q[l-1]=q_l
    p=[R/x for x in q]
    S2=q0; C=q0; acc=0.0   # acc=sum_{k<l}[nu_k - eta2 kappa_k sqrt(2/(pi p_{k+1}))]
    nu=[];ka=[];hat=[];ED=[]
    cross=0.0
    # track time-1 stream variance: H = H1 + c sum(ghat1 + D); D's are functions of correlated deltas
    for l in range(1,L+1):
        sl=np.sqrt(q[l-1]); Sl=np.sqrt(S2); om=C/(Sl*sl); th=np.sqrt(2/np.pi)*om
        mu=c*c*s1*s1/(Sl*sl)*acc
        x=g.normal(size=M); y=om*x+np.sqrt(max(1-om*om,0))*g.normal(size=M)
        zeta=s1*x; Zh=s1*y; pl1=p[l]; u=g.normal(size=M)*s2*np.sqrt(pl1)
        z1=Zh+(zeta>0)*(mu*u-eta1*th*np.sign(u)); ph=np.maximum(z1,0)
        nul=(u*ph).mean()/pl1; kal=((zeta>0)*ph).mean()
        hat.append(s2*s2*(ph**2).mean()); nu.append(nul); ka.append(kal)
        ED.append(nul*nul*pl1-2*nul*eta2*kal*np.sqrt(2*pl1/np.pi)+eta2**2*kal**2)
        C+=c*c*s2*s2*(np.maximum(zeta,0)*ph).mean()
        acc+=nul-eta2*kal*np.sqrt(2/(np.pi*pl1))
        # S_{l+1}^2 = q0 + c^2 sum hat + c^2 sum_{k,k'<=l} E D_k D_k'
        def EDD(a,b):
            if a==b: return ED[a]
            lo,hi=min(a,b),max(a,b); rr=np.sqrt(q[lo+1]/q[hi+1]); pa,pb=p[a+1],p[b+1]
            return nu[a]*nu[b]*rr*np.sqrt(pa*pb)-eta2*np.sqrt(2/np.pi)*rr*(nu[a]*ka[b]*np.sqrt(pa)+nu[b]*ka[a]*np.sqrt(pb))+eta2**2*ka[a]*ka[b]*(2/np.pi)*np.arcsin(rr)
        S2=q0+c*c*sum(hat)+c*c*sum(EDD(a,b) for a in range(l) for b in range(l))
    off=sum(EDD(a,b) for a in range(L) for b in range(L) if a!=b)
    tr=sum(hat)+sum(ED)
    return off/((L-1)*tr), off, tr, nu, ka
if __name__=="__main__":
    L=6;c=6**-.5
    print("limit",limit(L,c,.5,.7))
    n=int(sys.argv[1])
    for sd in range(3): print("sim",n,sd,sim(n,L,c,.5,.7,seed=sd))
