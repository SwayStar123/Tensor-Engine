# T-step sign descent, B=1, probe=train. Split each terminal write into TP noise (W2(0) phi(z^T) minus its
# projection on span{delta^s_{l+1}, s<T}) and drift (the rest). Report pooled off-diagonal sums.
import numpy as np, sys
def run(n,L,c,eta1,eta2,T,y=1.0,s1=1.2,s2=1.3,q0=1.0,seed=0,Rr=1.0):
    g=np.random.default_rng(seed)
    h1=g.normal(0,np.sqrt(q0),n); r=g.normal(0,np.sqrt(Rr),n)
    W1=[g.normal(0,s1/np.sqrt(n),(n,n)) for _ in range(L)]
    W2=[g.normal(0,s2/np.sqrt(n),(n,n)) for _ in range(L)]
    W20=[w.copy() for w in W2]
    def fwd():
        h=h1.copy(); cache=[]
        for l in range(L):
            s=np.sqrt((h**2).mean()); v=h/s; z=W1[l]@v; a=np.maximum(z,0); gl=W2[l]@a
            cache.append((s,v,z,a,gl)); h=h+c*gl
        return h,cache
    deltas=[[] for _ in range(L)]   # delta^s_{l+1}, scaled by n
    fs=[]
    for t in range(T):
        h,cache=fwd()
        s=np.sqrt((h**2).mean()); v=h/s; f=(r@v)/n; fs.append(f)
        chi=np.sign(f-y)
        d=(r-v*(v@r)/n)/s
        for l in reversed(range(L)):
            sl,vl,z,a,_=cache[l]
            deltas[l].append(d.copy())
            dz=(z>0)*(W2[l].T@d)
            G2=np.sign(d)[:,None]*np.sign(a)[None,:]
            G1=np.sign(dz)[:,None]*np.sign(vl)[None,:]
            dv=W1[l].T@dz
            d=d+c*(dv-vl*(vl@dv)/n)/sl
            W1[l]-=eta1/n*chi*G1; W2[l]-=eta2/n*chi*G2
    h,cache=fwd()
    s=np.sqrt((h**2).mean()); fs.append((r@(h/s))/n)
    N=[];Dr=[]
    for l in range(L):
        a=cache[l][3]; full=cache[l][4]
        raw=W20[l]@a
        B=np.array(deltas[l]).T
        coef=np.linalg.lstsq(B,raw,rcond=None)[0]
        noise=raw-B@coef
        N.append(noise); Dr.append(full-noise)
    N=np.array(N);Dr=np.array(Dr)
    off=lambda A,B_:( (A@B_.T).sum()-np.trace(A@B_.T))/n
    U=N+Dr; G=U@U.T/n
    return dict(f=[round(x,3) for x in fs], rho=(G.sum()/np.trace(G)-1)/(L-1), NN=off(N,N), ND2=2*off(N,Dr), DD=off(Dr,Dr), tr=np.trace(G))
if __name__=="__main__":
    n=int(sys.argv[1]); T=int(sys.argv[2]); L=int(sys.argv[3]); al=float(sys.argv[4]); e=float(sys.argv[5])
    c=L**-al
    for sd in range(3):
        o=run(n,L,c,.5*e,.7*e,T,seed=sd)
        print(n,T,sd,{k:(round(float(v),4) if not isinstance(v,list) else v) for k,v in o.items()})
