import json, numpy as np, time
from s2common import *
T0=time.time()
BUCK=[2,4,10,100,1000,10**12]
def stats(lo,hi,npass=4):
    # positions i in [lo,hi): ctx (t[i-1],t[i]) target t[i+1]
    a=t[lo-1:hi-1]; b=t[lo:hi]; c_=t[lo+1:hi+1]; npos=hi-lo
    acc=dict(b2=0.0,b2_normbyretained=0.0,b1_on_retained=0.0,drop2=0.0,b1_all=0.0,drop1=0.0,ctx_retained=0,ctx_total=0)
    bm=np.zeros(len(BUCK)-1); bb2=np.zeros(len(BUCK)-1); bb1=np.zeros(len(BUCK)-1)
    for r in range(npass):
        m=(b%npass==r)
        k2=((a[m].astype(np.uint64)*V+b[m])*V+c_[m]); k2.sort()
        nw=np.concatenate([[True],k2[1:]!=k2[:-1]]); st=np.flatnonzero(nw)
        cnt=np.diff(np.concatenate([st,[len(k2)]])).astype(np.float64); uk=k2[st]; del k2,nw
        ctx=uk//V; y=uk%V
        cs=np.concatenate([[0],np.flatnonzero(np.diff(ctx))+1]); Nc=np.add.reduceat(cnt,cs); sqc=np.add.reduceat(cnt*(cnt-1),cs)
        cu=ctx[cs]; ub=(cu%V).astype(np.int64)
        # bigram rows (same pass: all positions with current token u in this residue class)
        k1=(b[m].astype(np.uint32)*V+c_[m]); k1.sort()
        n1=np.concatenate([[True],k1[1:]!=k1[:-1]]); s1=np.flatnonzero(n1); c1=np.diff(np.concatenate([s1,[len(k1)]])).astype(np.float64); u1=(k1[s1]//V).astype(np.int64); del k1,n1
        Nu1=np.bincount(u1,weights=c1,minlength=V); sq1=np.bincount(u1,weights=c1*(c1-1),minlength=V)
        ok1=Nu1>=2; b1=np.zeros(V); b1[ok1]=sq1[ok1]/(Nu1[ok1]*(Nu1[ok1]-1))
        acc['b1_all']+=float((Nu1[ok1]/npos*b1[ok1]).sum()); acc['drop1']+=float(Nu1[~ok1].sum()/npos)
        ok=Nc>=2; beta2=np.zeros(len(Nc)); beta2[ok]=sqc[ok]/(Nc[ok]*(Nc[ok]-1))
        w=Nc/npos
        acc['b2']+=float((w[ok]*beta2[ok]).sum()); acc['drop2']+=float(w[~ok].sum())
        acc['b1_on_retained']+=float((w[ok]*b1[ub[ok]]).sum()); acc['ctx_retained']+=int(ok.sum()); acc['ctx_total']+=len(Nc)
        for i in range(len(BUCK)-1):
            mb=ok&(Nc>=BUCK[i])&(Nc<BUCK[i+1]); bm[i]+=w[mb].sum(); bb2[i]+=(w[mb]*beta2[mb]).sum(); bb1[i]+=(w[mb]*b1[ub[mb]]).sum()
    acc['b2_normbyretained']=acc['b2']/(1-acc['drop2']); acc['b1_on_retained_norm']=acc['b1_on_retained']/(1-acc['drop2'])
    acc['buckets']=[{'N_ctx':f'{BUCK[i]}-{BUCK[i+1]-1 if BUCK[i+1]<10**12 else "inf"}','mass':float(bm[i]),'beta2_mean':float(bb2[i]/bm[i]) if bm[i] else None,'beta1_mean_same_rows':float(bb1[i]/bm[i]) if bm[i] else None} for i in range(len(BUCK)-1)]
    acc['n_positions']=int(npos); return acc
n_=n-1
sub={'eighth_first':(1,n_//8),'quarter_first':(1,n_//4),'half_first':(1,n_//2),'half_second':(n_//2,n_),'full':(1,n_)}
R={}
for nm,(lo,hi) in sub.items():
    R[nm]=stats(lo,hi); print(f'[{time.time()-T0:.0f}s]',nm,{k:v for k,v in R[nm].items() if k!='buckets'},flush=True)
    json.dump(R,open('s2_e.json','w'),indent=1)
